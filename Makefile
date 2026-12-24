# Benchmark programs for sparse matrix-vector multiply
#
# Copyright (C) 2023 James D. Trotter
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see
# <https://www.gnu.org/licenses/>.
#
# Authors: James D. Trotter <james@simula.no>
#
# Target overview:
#   all    build upstream csrspmv/ellspmv plus the local driver and tests
#   driver build tools/spmv_driver only
#   tests  build tests/test_kernels only
#   check  run unit tests and a smoke benchmark on test.mtx
#   clean  remove build products

CC := gcc
LDFLAGS ?= -lm
BUILD := build

# Shell-specific helpers. On Windows (PowerShell/cmd) GNU Make would otherwise
# run POSIX commands such as `rm` or `mkdir -p`, which do not exist there.
ifeq ($(OS),Windows_NT)
EXE := .exe
SHELL := cmd.exe
MAKE_BUILD_DIR := if not exist "$(BUILD)" mkdir "$(BUILD)"
CLEAN_PRODUCTS := del /Q *.o 2>NUL & rmdir /S /Q "$(BUILD)" 2>NUL & del /Q tools\spmv_driver$(EXE) tools\bw_stream$(EXE) tools\cpu_peak$(EXE) tests\test_kernels$(EXE) tests\test_edge_cases$(EXE) 2>NUL & exit /b 0
else
EXE :=
MAKE_BUILD_DIR := mkdir -p "$(BUILD)"
CLEAN_PRODUCTS := rm -f *.o csrspmv ellspmv; rm -rf "$(BUILD)" tools/spmv_driver tools/bw_stream tools/cpu_peak tests/test_kernels tests/test_edge_cases
endif

# ---------------------------------------------------------------------------
# Upstream programs (csrspmv / ellspmv). win_compat.h is a no-op on POSIX and
# provides a sysconf() shim for MinGW-w64 on Windows.
# ---------------------------------------------------------------------------
UP_CFLAGS := -O2 -g -Wall -fopenmp -include win_compat.h

csrspmv := csrspmv$(EXE)
ellspmv := ellspmv$(EXE)

papi_util.o: papi_util.c papi_util.h
	$(CC) -c $(UP_CFLAGS) $< -o $@

csrspmv_c_sources = csrspmv.c
csrspmv_c_headers = papi_util.h
csrspmv_c_objects := $(foreach x,$(csrspmv_c_sources),$(x:.c=.o))
$(csrspmv_c_objects): %.o: %.c $(csrspmv_c_headers)
	$(CC) -c $(UP_CFLAGS) $< -o $@
$(csrspmv): $(csrspmv_c_objects) papi_util.o
	$(CC) $(UP_CFLAGS) $^ $(LDFLAGS) -o $@

ellspmv_c_sources = ellspmv.c
ellspmv_c_headers = papi_util.h
ellspmv_c_objects := $(foreach x,$(ellspmv_c_sources),$(x:.c=.o))
$(ellspmv_c_objects): %.o: %.c $(ellspmv_c_headers)
	$(CC) -c $(UP_CFLAGS) $< -o $@
$(ellspmv): $(ellspmv_c_objects) papi_util.o
	$(CC) $(UP_CFLAGS) $^ $(LDFLAGS) -o $@

# ---------------------------------------------------------------------------
# Local additions: CSR kernels and benchmark driver.
# Each level is compiled in its own translation unit so its flags are part of
# the ablation: L0 is -O2 only, L1/L2/L3 get -O3 -march=native (+ISA/OpenMP).
# ---------------------------------------------------------------------------
COMMON := -std=c11 -Wall -Wextra -Iinclude

driver := tools/spmv_driver$(EXE)
bw_stream := tools/bw_stream$(EXE)
cpu_peak := tools/cpu_peak$(EXE)
tests := tests/test_kernels$(EXE)
edge := tests/test_edge_cases$(EXE)

$(BUILD):
	@$(MAKE_BUILD_DIR)

$(BUILD)/csr_io.o: src/csr_io.c include/csr.h | $(BUILD)
	$(CC) $(COMMON) -O2 -c $< -o $@

$(BUILD)/csr_baseline.o: src/csr_baseline.c include/csr.h | $(BUILD)
	$(CC) $(COMMON) -O2 -c $< -o $@

$(BUILD)/spmv_l1.o: src/spmv_l1.c include/csr.h | $(BUILD)
	$(CC) $(COMMON) -O3 -march=native -funroll-loops -c $< -o $@

$(BUILD)/spmv_l2.o: src/spmv_l2.c include/csr.h | $(BUILD)
	$(CC) $(COMMON) -O3 -march=native -mavx2 -mfma -c $< -o $@

$(BUILD)/spmv_l3.o: src/spmv_l3.c include/csr.h | $(BUILD)
	$(CC) $(COMMON) -O3 -march=native -funroll-loops -fopenmp -c $< -o $@

# L4 formats: conversion + single-threaded kernel per format.
$(BUILD)/format_ell.o: src/format_ell.c include/csr.h | $(BUILD)
	$(CC) $(COMMON) -O3 -march=native -funroll-loops -c $< -o $@

$(BUILD)/format_sell.o: src/format_sell.c include/csr.h | $(BUILD)
	$(CC) $(COMMON) -O3 -march=native -funroll-loops -c $< -o $@

$(BUILD)/format_bcsr.o: src/format_bcsr.c include/csr.h | $(BUILD)
	$(CC) $(COMMON) -O3 -march=native -funroll-loops -c $< -o $@

$(BUILD)/spmv_driver.o: tools/spmv_driver.c include/csr.h | $(BUILD)
	$(CC) $(COMMON) -O2 -c $< -o $@

$(driver): $(BUILD)/spmv_driver.o $(BUILD)/csr_io.o $(BUILD)/csr_baseline.o \
           $(BUILD)/spmv_l1.o $(BUILD)/spmv_l2.o $(BUILD)/spmv_l3.o \
           $(BUILD)/format_ell.o $(BUILD)/format_sell.o $(BUILD)/format_bcsr.o
	$(CC) -fopenmp $^ -o $@ $(LDFLAGS)

# STREAM-style bandwidth benchmark (Roofline memory ceiling).
$(bw_stream): tools/bw_stream.c | $(BUILD)
	$(CC) $(COMMON) -O3 -march=native -funroll-loops $< -o $@ $(LDFLAGS)

# Double-precision FMA throughput microbenchmark (Roofline compute ceiling).
$(cpu_peak): tools/cpu_peak.c | $(BUILD)
	$(CC) $(COMMON) -O3 -march=native -mfma -funroll-loops -fopenmp $< -o $@ $(LDFLAGS)

$(tests): tests/test_kernels.c include/csr.h $(BUILD)/csr_io.o $(BUILD)/csr_baseline.o \
          $(BUILD)/spmv_l1.o $(BUILD)/spmv_l2.o $(BUILD)/spmv_l3.o \
          $(BUILD)/format_ell.o $(BUILD)/format_sell.o $(BUILD)/format_bcsr.o
	$(CC) $(COMMON) -O2 tests/test_kernels.c $(BUILD)/csr_io.o $(BUILD)/csr_baseline.o \
	      $(BUILD)/spmv_l1.o $(BUILD)/spmv_l2.o $(BUILD)/spmv_l3.o \
	      $(BUILD)/format_ell.o $(BUILD)/format_sell.o $(BUILD)/format_bcsr.o \
	      -fopenmp -o $@ $(LDFLAGS)

# Edge-case tests: empty/1x1/skewed/duplicates/aspect/partial blocks/caps.
$(edge): tests/test_edge_cases.c include/csr.h $(BUILD)/csr_io.o $(BUILD)/csr_baseline.o \
         $(BUILD)/spmv_l1.o $(BUILD)/spmv_l2.o $(BUILD)/spmv_l3.o \
         $(BUILD)/format_ell.o $(BUILD)/format_sell.o $(BUILD)/format_bcsr.o
	$(CC) $(COMMON) -O2 tests/test_edge_cases.c $(BUILD)/csr_io.o $(BUILD)/csr_baseline.o \
	      $(BUILD)/spmv_l1.o $(BUILD)/spmv_l2.o $(BUILD)/spmv_l3.o \
	      $(BUILD)/format_ell.o $(BUILD)/format_sell.o $(BUILD)/format_bcsr.o \
	      -fopenmp -o $@ $(LDFLAGS)

all: $(csrspmv) $(ellspmv) $(driver) $(bw_stream) $(cpu_peak) $(tests) $(edge)

.PHONY: all check clean driver tests edge stream peak

driver: $(driver)

tests: $(tests)

edge: $(edge)
	./$(edge)

stream: $(bw_stream)
	./$(bw_stream) --id stream

peak: $(cpu_peak)
	./$(cpu_peak) --id peak

check: $(tests) $(edge) $(driver) $(bw_stream) $(cpu_peak)
	./$(tests)
	./$(edge)
	./$(bw_stream) --self-test
	./$(cpu_peak) --self-test
	./$(driver) --mtx test.mtx --config L0 --warmup 1 --repeat 3 --id test
	./$(driver) --mtx test.mtx --config L1 --warmup 1 --repeat 3 --id test
	./$(driver) --mtx test.mtx --config L2 --warmup 1 --repeat 3 --id test
	./$(driver) --mtx test.mtx --config L3 --threads 4 --warmup 1 --repeat 3 --id test
	./$(driver) --mtx test.mtx --config ELL --warmup 1 --repeat 3 --id test
	./$(driver) --mtx test.mtx --config SELL --warmup 1 --repeat 3 --id test
	./$(driver) --mtx test.mtx --config BCSR --warmup 1 --repeat 3 --id test

clean:
	-$(CLEAN_PRODUCTS)
