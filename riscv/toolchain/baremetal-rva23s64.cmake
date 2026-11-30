# ===========================================================================
# baremetal-rva23s64.cmake — CMake toolchain file for dhewm3 bare-metal RISC-V64
#
# Phase 5 (ROADMAP.md). Cross-compiles the engine + idLib + hardlinked game
# (and the gl4es/softgles2 bridge) for QEMU `virt` with NO operating system,
# booted by OpenSBI in S-mode (see riscv/dos/boot/).
#
# Usage:
#   cmake -S neo -B build-rv \
#         -DCMAKE_TOOLCHAIN_FILE=$PWD/riscv/toolchain/baremetal-rva23s64.cmake \
#         -DBAREMETAL=ON -DHARDLINK_GAME=ON -DBASE=ON -DD3XP=OFF \
#         -DDEDICATED=OFF -DSDL2=OFF -DSDL3=OFF -DIMGUI=OFF -DONATIVE=OFF
#
# Toolchain contract:
#   * Compiler: build/toolchain/install/bin/riscv64-unknown-elf-*, GCC 16 (newlib).
# * ISA/ABI   : -march=$(BM_MARCH)
#                 -mabi=lp64d -mcmodel=medany  (matches the riscv/dos/tests/boot/Makefile ARCH).
#   * The ISA above with -mabi=lp64d resolves to the TOP-LEVEL (non-multilib)
#     libgcc / libc / libm / libsupc++ / libstdc++ under build/toolchain/install — those are
#     the libraries this build links against.
#   * EXCEPTIONS STAY ON (doc 15 §1.2 / doc 00 §C.9): common->Error() throws
#     idException caught in Frame()/Init(); hence -lsupc++ -lgcc_eh and the
#     engine linker script must KEEP .eh_frame(_hdr) (dos/boot/linker.ld discards
#     them — engine.ld must not).
# ===========================================================================

# --- Generic = no target OS (bare metal). Disables CMake's OS feature probing. ---
set(CMAKE_SYSTEM_NAME      Generic)
set(CMAKE_SYSTEM_PROCESSOR riscv64)
set(CMAKE_CROSSCOMPILING   TRUE)

# --- Compiler / binutils (absolute paths; override -DRISCV_TOOLCHAIN_PREFIX) ---
if(NOT DEFINED RISCV_TOOLCHAIN_PREFIX)
	get_filename_component(BM_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
	set(RISCV_TOOLCHAIN_PREFIX "${BM_REPO_ROOT}/build/toolchain/install/bin/riscv64-unknown-elf-")
endif()

set(BM_HOST_EXE "")
if(CMAKE_HOST_WIN32)
    set(BM_HOST_EXE ".exe")
endif()
set(CMAKE_C_COMPILER   "${RISCV_TOOLCHAIN_PREFIX}gcc${BM_HOST_EXE}")
set(CMAKE_CXX_COMPILER "${RISCV_TOOLCHAIN_PREFIX}g++${BM_HOST_EXE}")
set(CMAKE_ASM_COMPILER "${RISCV_TOOLCHAIN_PREFIX}gcc${BM_HOST_EXE}")
set(CMAKE_AR           "${RISCV_TOOLCHAIN_PREFIX}ar${BM_HOST_EXE}"      CACHE FILEPATH "")
set(CMAKE_RANLIB       "${RISCV_TOOLCHAIN_PREFIX}ranlib${BM_HOST_EXE}"  CACHE FILEPATH "")
set(CMAKE_OBJCOPY      "${RISCV_TOOLCHAIN_PREFIX}objcopy${BM_HOST_EXE}" CACHE FILEPATH "")
set(CMAKE_SIZE         "${RISCV_TOOLCHAIN_PREFIX}size${BM_HOST_EXE}"    CACHE FILEPATH "")

# --- The compiler check must NOT try to link a hosted executable (we have no
#     OS startup files / syscalls yet at configure time). A static-library
#     try-compile only needs the assembler + archiver. ---
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

# --- ISA / ABI. medany is mandatory: static window at 0x80200000, heap far
#     above (doc 00 §A.10). ---
set(BM_RVV_VLEN "256" CACHE STRING "Exact RVV VLEN used by this dOS image")
set_property(CACHE BM_RVV_VLEN PROPERTY STRINGS 128 256 512 1024 2048)
if(NOT BM_RVV_VLEN MATCHES "^(128|256|512|1024|2048)$")
	message(FATAL_ERROR "BM_RVV_VLEN must be 128, 256, 512, 1024 or 2048")
endif()
math(EXPR BM_SIMT_LANES "${BM_RVV_VLEN} / 16") # e32m2 VLMAX
# BM_VECTOR=OFF builds the scalar RVA-less baseline: plain rv64imafdc
# (== rv64gc), no V, no Zb*/Zk*/Zfh, no fixed-VLEN codegen. softgles2, the
# boot runtime and dos_virtio_gpu already carry non-RVV reference paths
# behind __riscv_v_intrinsic, so this selects those instead of the RVV
# kernels. The renderer is MUCH slower this way -- it is a portability
# target, not a shipping configuration.
option(BM_VECTOR "Build with the RVV vector profile (OFF = scalar rv64imafdc)" ON)
# BM_ISA picks the vector base: rv64gcbv (default: canonical RV64GC + B + V),
# rv64gcv (plain RVV 1.0), rv64gcvb (rv64gcv + Zba/Zbb/Zbs), rva23noh (mandatory
# RVA23S64 minus H), or rva23s64 (RVA23S64 + optional crypto/half-float extras).
# All use fixed-VLEN codegen at BM_RVV_VLEN.
set(BM_ISA "rv64gcbv" CACHE STRING "Vector ISA base: rv64gcbv, rva23s64, rv64gcv, rv64gcvb, or rva23noh")
set_property(CACHE BM_ISA PROPERTY STRINGS rva23s64 rv64gcv rv64gcvb rv64gcbv rva23noh)
if(NOT BM_ISA MATCHES "^(rva23s64|rv64gcv|rv64gcvb|rv64gcbv|rva23noh)$")
	message(FATAL_ERROR "BM_ISA must be rva23s64, rv64gcv, rv64gcvb, rv64gcbv, or rva23noh")
endif()
if(BM_VECTOR)
	if(BM_ISA STREQUAL "rv64gcv")
		set(BM_MARCH "rv64gcv_zvl${BM_RVV_VLEN}b")
	elseif(BM_ISA STREQUAL "rv64gcvb")
		set(BM_MARCH "rv64gcv_zba_zbb_zbs_zvl${BM_RVV_VLEN}b")
	elseif(BM_ISA STREQUAL "rv64gcbv")
		set(BM_MARCH "rv64gcbv_zvl${BM_RVV_VLEN}b")
	elseif(BM_ISA STREQUAL "rva23noh")
		set(BM_MARCH "rva23u64_zifencei_ssccptr_sscofpmf_sscounterenw_ssnpm_ssstateen_sstc_sstvala_sstvecd_ssu64xl_svade_svbare_svinval_svnapot_svpbmt_zvl${BM_RVV_VLEN}b")
	else()
		set(BM_MARCH "rva23s64_zbc_zbkb_zbkc_zbkx_zfh_zvfh_zvfbfmin_zvfbfwma_zvbc_zvkg_zvkned_zvknha_zvknhb_zvksc_zvksed_zvksg_zvksh_zvl${BM_RVV_VLEN}b")
	endif()
	# Extra multi-letter extensions spliced in before _zvl, e.g. "_zicboz_zfa_zvbb" on
	# rv64gcvb for a core that has them (dOS probes each at boot via __riscv_<ext>).
	set(BM_MARCH_EXTRA "" CACHE STRING "Extra -march extensions, e.g. _zicboz_zfa_zvbb")
	if(BM_MARCH_EXTRA)
		string(REPLACE "_zvl${BM_RVV_VLEN}b" "${BM_MARCH_EXTRA}_zvl${BM_RVV_VLEN}b" BM_MARCH "${BM_MARCH}")
	endif()
	set(BM_VECTOR_FLAGS "-mrvv-vector-bits=zvl")
else()
	# Canonical extension order; "rv64imacfdc" is rejected by GCC (dup 'c').
	set(BM_MARCH "rv64imafdc")
	set(BM_VECTOR_FLAGS "")
	# No vsetvl to query: keep the SoA stride at the softgles2 header default
	# so the multithread tile height (SGL_SIMT_LANES/4) stays the validated 16.
	set(BM_SIMT_LANES 64)
endif()
set(BM_ARCH_FLAGS "-march=${BM_MARCH} -mabi=lp64d -mcmodel=medany")

# Existing build directories cache CMAKE_*_FLAGS after the first configure, so
# changing *_INIT above is not enough. Migrate only the previous exact -march
# token and leave any locally-added flags intact.
function(bm_migrate_cached_march var_name)
	if(DEFINED ${var_name})
		set(_bm_value "${${var_name}}")
		string(REGEX REPLACE "zvl(128|256|512|1024|2048)b" "zvl${BM_RVV_VLEN}b" _bm_value "${_bm_value}")
		string(REGEX REPLACE "-DSGL_SIMT_LANES=[0-9]+" "-DSGL_SIMT_LANES=${BM_SIMT_LANES}" _bm_value "${_bm_value}")
		string(REPLACE "-march=rva23s64_zvl256b " "-march=${BM_MARCH} " _bm_value "${_bm_value} ")
		string(REPLACE "-march=rva23s64_zbc_zbkb_zbkc_zbkx_zfh_zvfh_zvfbfwma_zvbc_zvkng_zvksg_zvl1024b " "-march=${BM_MARCH} " _bm_value "${_bm_value} ")
		string(REPLACE "-march=rva23s64 " "-march=${BM_MARCH} " _bm_value "${_bm_value} ")
		if(BM_VECTOR)
			# Switching BM_ISA in an existing tree: swap either vector base.
			string(REGEX REPLACE "-march=(rva23s64|rva23u64|rv64gcv|rv64gcbv)[^ ]*" "-march=${BM_MARCH}" _bm_value "${_bm_value}")
		else()
			string(REGEX REPLACE "-march=rva23s64[^ ]*" "-march=${BM_MARCH}" _bm_value "${_bm_value}")
			string(REGEX REPLACE " ?-mrvv-vector-bits=[^ ]*" "" _bm_value "${_bm_value}")
		endif()
		# Fixed-VLEN codegen (RVV audit §2): QEMU pins -cpu rva23s64,vlen=1024, so
		# let GCC treat the vector width as the compile-time constant zvl minimum
		# (1024b). Folds every `csrr vlenb` + shift into immediates: measured
		# simt_run_ir -8.8%, sgl_raster_tri_prog -22.6%. C/C++ only (the assembler
		# does not need it); safe because runtime VLEN never differs from 1024.
		if(BM_VECTOR AND (NOT "${var_name}" STREQUAL "CMAKE_ASM_FLAGS") AND (NOT "${_bm_value}" MATCHES "mrvv-vector-bits"))
			string(APPEND _bm_value " -mrvv-vector-bits=zvl")
		endif()
		if((NOT "${var_name}" STREQUAL "CMAKE_ASM_FLAGS") AND (NOT "${_bm_value}" MATCHES "SGL_SIMT_LANES"))
			string(APPEND _bm_value " -DSGL_SIMT_LANES=${BM_SIMT_LANES}")
		endif()
		string(STRIP "${_bm_value}" _bm_value)
		set(${var_name} "${_bm_value}" CACHE STRING "" FORCE)
	endif()
endfunction()

foreach(_bm_flag_var CMAKE_C_FLAGS CMAKE_CXX_FLAGS CMAKE_ASM_FLAGS)
	bm_migrate_cached_march(${_bm_flag_var})
endforeach()

# --- Freestanding-friendly codegen shared by C and C++. ---
#     * -ffreestanding         : no hosted-environment assumptions.
#     * -fno-pic / -fno-common : fixed-address static image, no GOT/COMMON.
#     * -fno-stack-protector   : no __stack_chk_guard / TLS canary.
#     * -fno-strict-aliasing   : the SW rasteriser type-puns RGBA8 <-> uint32.
set(BM_COMMON_FLAGS "${BM_ARCH_FLAGS} ${BM_VECTOR_FLAGS} -DSGL_SIMT_LANES=${BM_SIMT_LANES} -ffreestanding -fno-pic -fno-common -fno-stack-protector -fno-strict-aliasing")

# --- C++ extras. CORRECTION vs the original plan (verified building the engine,
#     see riscv/docs/design/31-engine-crossbuild-status.md §"toolchain"):
#     * -fno-rtti is NOT usable: the dhewm3 renderer/framework use dynamic_cast<>
#       extensively and CVarSystem.h uses typeid(). RTTI must stay ON.
#     * -ffreestanding is NOT usable for C++: GCC 16's libstdc++ refuses its
#       hosted headers (<cmath>/<typeinfo>/...) when __STDC_HOSTED__==0
#       ("This header is not available in freestanding mode."). newlib here is
#       effectively hosted (we supply the syscalls), so C++ must be compiled
#       HOSTED. The C flags keep -ffreestanding (SDL3's C build relies on it and
#       is already prebuilt; gl4es/softgles2/boot are C too).
#     * -fno-threadsafe-statics : single cooperative hart -> trivial guards (kept).
#     * NOT -fno-exceptions — exceptions are load-bearing (common->Error throws).
set(BM_CXX_COMMON_FLAGS "${BM_ARCH_FLAGS} ${BM_VECTOR_FLAGS} -DSGL_SIMT_LANES=${BM_SIMT_LANES} -fno-pic -fno-common -fno-stack-protector -fno-strict-aliasing")
set(BM_CXX_EXTRA "-fno-threadsafe-statics")

set(CMAKE_C_FLAGS_INIT   "${BM_COMMON_FLAGS}")
set(CMAKE_CXX_FLAGS_INIT "${BM_CXX_COMMON_FLAGS} ${BM_CXX_EXTRA}")
set(CMAKE_ASM_FLAGS_INIT "${BM_ARCH_FLAGS}")

# Pin -O2. CMake's default Release flags are "-O3 -DNDEBUG", but -O3 is MEASURED
# slower than -O2 for our RVV software renderer on the actual target: it
# vectorises more but at the cost of extra register spills + ~60% code bloat, and
# the RV/QEMU SIMT path runs ~8-20% SLOWER (host x86 benefits, RV does not). See
# riscv/docs/perf/02-rvv-codegen.md. Keep -DNDEBUG (asserts off in release).
set(CMAKE_C_FLAGS_RELEASE_INIT   "-O2 -DNDEBUG")
set(CMAKE_CXX_FLAGS_RELEASE_INIT "-O2 -DNDEBUG")

# --- Link model. -nostdlib: we supply CRT (riscv/dos/boot), libc/libm (newlib over
#     SBI), softgles2, gl4es and the C++ ABI glue ourselves. The engine linker
#     script (riscv/dos/engine/engine.ld) raises the RAM window above dos/boot/linker.ld
#     and KEEPS .eh_frame(_hdr). -lgcc/-lgcc_eh/-lsupc++ provide the unwinder +
#     minimal C++ support lib (added after our objects by the engine CMake). ---
set(BM_LINKER_SCRIPT "${CMAKE_CURRENT_LIST_DIR}/../dos/engine/engine.ld")
get_filename_component(BM_LINKER_SCRIPT "${BM_LINKER_SCRIPT}" ABSOLUTE)
# Migrate only the previous default; preserve explicitly selected board layouts.
get_filename_component(BM_OLD_LINKER_SCRIPT "${CMAKE_CURRENT_LIST_DIR}/../engine/engine.ld" ABSOLUTE)
if(DEFINED BAREMETAL_ENGINE_LD)
	get_filename_component(BM_CACHED_LINKER_SCRIPT "${BAREMETAL_ENGINE_LD}" ABSOLUTE)
	if(BM_CACHED_LINKER_SCRIPT STREQUAL BM_OLD_LINKER_SCRIPT)
		set(BAREMETAL_ENGINE_LD "${BM_LINKER_SCRIPT}" CACHE FILEPATH "engine linker script" FORCE)
	endif()
endif()
set(CMAKE_EXE_LINKER_FLAGS_INIT
	"-nostdlib -static -Wl,--gc-sections -Wl,--build-id=none")
# (The engine target itself adds  -T <engine.ld>  and the lib group; see
#  neo/CMakeLists.txt BAREMETAL branch. We keep the script path discoverable.)
set(BAREMETAL_ENGINE_LD "${BM_LINKER_SCRIPT}" CACHE FILEPATH "engine linker script")

# --- Do not search the host sysroot for programs/libs/headers. ---
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# --- Static archives only; no shared libs / no -rdynamic on bare metal. ---
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_EXE_LINKER_FLAGS_INIT "${CMAKE_EXE_LINKER_FLAGS_INIT}")

# Marker the engine CMake can test instead of re-deriving the target.
set(BAREMETAL ON CACHE BOOL "Bare-metal RISC-V64 cross build" FORCE)
