ARCH ?= sm_80
NVCC ?= nvcc
NVCCFLAGS = -O2 -std=c++17 -arch=$(ARCH) -lineinfo --expt-relaxed-constexpr

BINS = attention_naive fused_qkv
EXERCISE_BINS = exercises/01_causal_mask_starter exercises/01_causal_mask_solution

.PHONY: all clean run exercises
all: $(BINS)
%: %.cu ../common/cuda_utils.h
	$(NVCC) $(NVCCFLAGS) $< -o $@
exercises: $(EXERCISE_BINS)
exercises/%: exercises/%.cu ../common/cuda_utils.h ../common/cpu_ref.h ../common/check.h
	$(NVCC) $(NVCCFLAGS) $< -o $@
run: all
	@./fused_qkv; echo; ./attention_naive --T=128 --D=64
clean: ; rm -f $(BINS) $(EXERCISE_BINS)
