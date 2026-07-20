# Recursive Makefile for all CUDA tutorial chapters.
# This mirrors the top-level Makefile but is rooted at code/.

ARCH ?= sm_80
export ARCH

CHAPTERS := \
	ch01_intro ch02_hello ch03_threads ch04_arch \
	ch05_memory ch06_tile ch07_reduce ch08_async \
	ch09_gemm ch10_softmax ch11_attention ch12_flashattn \
	ch13_llm_parts ch14_mini_llm ch15_profiling

.PHONY: all clean run bench verify help $(CHAPTERS)

help:
	@echo "Targets:"
	@echo "  make all                   build every chapter (ARCH=$(ARCH))"
	@echo "  make clean                 clean every chapter"
	@echo "  make run                   build + execute every chapter's demos"
	@echo "  make bench                 run benchmarks (core chapters only)"
	@echo "  make verify                run static tutorial quality gates"
	@echo "  make ch15_profiling        build only the profiling chapter"

all:
	@for c in $(CHAPTERS); do \
		echo "==> $$c"; \
		$(MAKE) -C $$c ARCH=$(ARCH) all || exit 1; \
	done

clean:
	@for c in $(CHAPTERS); do \
		$(MAKE) -C $$c clean; \
	done

run:
	@for c in $(CHAPTERS); do \
		echo "==> running $$c"; \
		$(MAKE) -C $$c ARCH=$(ARCH) run || exit 1; \
	done

bench:
	@for c in ch05_memory ch06_tile ch09_gemm ch12_flashattn ch14_mini_llm ch15_profiling; do \
		echo "==> benching $$c"; \
		$(MAKE) -C $$c ARCH=$(ARCH) bench; \
	done

verify:
	$(MAKE) -C .. verify

$(CHAPTERS):
	$(MAKE) -C $@ ARCH=$(ARCH) all
