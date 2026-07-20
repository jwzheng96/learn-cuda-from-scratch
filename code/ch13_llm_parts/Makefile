ARCH ?= sm_80
NVCC ?= nvcc
NVCCFLAGS = -O2 -std=c++17 -arch=$(ARCH) -lineinfo

BINS = rope swiglu kv_cache sampling
EXERCISE_BINS = exercises/01_topk_starter exercises/01_topk_solution

.PHONY: all clean run exercises
all: $(BINS)
%: %.cu ../common/cuda_utils.h
	$(NVCC) $(NVCCFLAGS) $< -o $@
exercises: $(EXERCISE_BINS)
exercises/%: exercises/%.cu ../common/cuda_utils.h ../common/check.h
	$(NVCC) $(NVCCFLAGS) $< -o $@
run: all
	@for b in $(BINS); do echo "--- $$b ---"; ./$$b; done
clean: ; rm -f $(BINS) $(EXERCISE_BINS)
