ARCH ?= sm_80
NVCC ?= nvcc
NVCCFLAGS = -O2 -std=c++17 -arch=$(ARCH) -lineinfo

BINS = softmax online_softmax rmsnorm
EXERCISE_BINS = exercises/01_masked_softmax_starter exercises/01_masked_softmax_solution

.PHONY: all clean run exercises
all: $(BINS)
%: %.cu ../common/cuda_utils.h
	$(NVCC) $(NVCCFLAGS) $< -o $@
exercises: $(EXERCISE_BINS)
exercises/%: exercises/%.cu ../common/cuda_utils.h ../common/check.h
	$(NVCC) $(NVCCFLAGS) $< -o $@
run: all
	@./softmax; echo; ./online_softmax; echo; ./rmsnorm
clean: ; rm -f $(BINS) $(EXERCISE_BINS)
