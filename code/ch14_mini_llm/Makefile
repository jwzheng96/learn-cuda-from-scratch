ARCH ?= sm_80
NVCC ?= nvcc
NVTX ?= 1
NVCCFLAGS = -O2 -std=c++17 -arch=$(ARCH) -lineinfo --expt-relaxed-constexpr
LDLIBS =

ifeq ($(NVTX),1)
NVCCFLAGS += -DUSE_NVTX
LDLIBS += -lnvToolsExt
endif

BINS = mini_llm
EXERCISE_BINS = exercises/01_kv_cache_index_starter exercises/01_kv_cache_index_solution

.PHONY: all clean run bench exercises
all: $(BINS)
mini_llm: mini_llm.cu ../common/cuda_utils.h
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDLIBS)
exercises: $(EXERCISE_BINS)
exercises/%: exercises/%.cu ../common/check.h
	$(NVCC) $(NVCCFLAGS) $< -o $@

run: all
	@./mini_llm --weights=../../data/gpt2-small.bin --tokens=15496,11,612,318 --max_new=10
bench: all
	@if [ -f ../../data/gpt2-small.bin ]; then \
		./mini_llm --weights=../../data/gpt2-small.bin --tokens=15496,11,612,318 --max_new=16 --profile; \
	else \
		echo "skip ch14 bench: ../../data/gpt2-small.bin missing; run data/download_gpt2.py first"; \
	fi
clean: ; rm -f $(BINS) $(EXERCISE_BINS)
