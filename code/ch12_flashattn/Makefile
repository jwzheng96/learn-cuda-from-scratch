ARCH ?= sm_80
NVCC ?= nvcc
NVCCFLAGS = -O2 -std=c++17 -arch=$(ARCH) -lineinfo

BINS = flash_attn_v1
EXERCISE_BINS = exercises/01_partial_tile_starter exercises/01_partial_tile_solution

.PHONY: all clean run bench exercises
all: $(BINS)
%: %.cu ../common/cuda_utils.h
	$(NVCC) $(NVCCFLAGS) $< -o $@
exercises: $(EXERCISE_BINS)
exercises/%: exercises/%.cu ../common/cuda_utils.h ../common/check.h
	$(NVCC) $(NVCCFLAGS) $< -o $@

run: all
	@./flash_attn_v1 --T=256
	@./flash_attn_v1 --T=1024
	@./flash_attn_v1 --T=4096
bench: run
clean: ; rm -f $(BINS) $(EXERCISE_BINS)
