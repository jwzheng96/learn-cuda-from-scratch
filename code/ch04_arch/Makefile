ARCH ?= sm_80
NVCC ?= nvcc
NVCCFLAGS = -O2 -std=c++17 -arch=$(ARCH) -lineinfo

BINS = warp_divergence occupancy_probe
EXERCISE_BINS = exercises/01_warp_branch_layout_starter exercises/01_warp_branch_layout_solution

.PHONY: all clean run exercises
all: $(BINS)
%: %.cu ../common/cuda_utils.h
	$(NVCC) $(NVCCFLAGS) $< -o $@
exercises: $(EXERCISE_BINS)
exercises/%: exercises/%.cu ../common/cuda_utils.h ../common/check.h
	$(NVCC) $(NVCCFLAGS) $< -o $@

run: all
	@echo "--- warp_divergence ---"; ./warp_divergence
	@echo; echo "--- occupancy_probe ---"; ./occupancy_probe

clean: ; rm -f $(BINS) $(EXERCISE_BINS)
