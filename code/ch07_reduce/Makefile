ARCH ?= sm_80
NVCC ?= nvcc
NVCCFLAGS = -O2 -std=c++17 -arch=$(ARCH) -lineinfo

BINS = reduce_v1_to_v5 scan histogram
EXERCISE_BINS = exercises/01_block_reduce_starter exercises/01_block_reduce_solution

.PHONY: all clean run exercises
all: $(BINS)
%: %.cu ../common/cuda_utils.h
	$(NVCC) $(NVCCFLAGS) $< -o $@
exercises: $(EXERCISE_BINS)
exercises/%: exercises/%.cu ../common/cuda_utils.h ../common/check.h
	$(NVCC) $(NVCCFLAGS) $< -o $@
run: all
	@./reduce_v1_to_v5
	@echo; ./scan
	@echo; ./histogram
clean: ; rm -f $(BINS) $(EXERCISE_BINS)
