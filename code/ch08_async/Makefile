ARCH ?= sm_80
NVCC ?= nvcc
NVCCFLAGS = -O2 -std=c++17 -arch=$(ARCH) -lineinfo

BINS = multi_stream cuda_graph_demo
EXERCISE_BINS = exercises/01_stream_overlap_starter exercises/01_stream_overlap_solution

.PHONY: all clean run exercises
all: $(BINS)
%: %.cu ../common/cuda_utils.h
	$(NVCC) $(NVCCFLAGS) $< -o $@
exercises: $(EXERCISE_BINS)
exercises/%: exercises/%.cu ../common/cuda_utils.h ../common/check.h
	$(NVCC) $(NVCCFLAGS) $< -o $@
run: all
	@./multi_stream; echo; ./cuda_graph_demo
clean: ; rm -f $(BINS) $(EXERCISE_BINS)
