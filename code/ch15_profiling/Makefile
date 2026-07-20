ARCH ?= sm_80
NVCC ?= nvcc
NVTX ?= 1

NVCCFLAGS = -O2 -std=c++17 -arch=$(ARCH) -lineinfo --expt-relaxed-constexpr
LDLIBS =

ifeq ($(NVTX),1)
NVCCFLAGS += -DUSE_NVTX
LDLIBS += -lnvToolsExt
endif

BINS = profiling_ranges decode_roofline chunked_prefill_profile quant_decode_profile kv_cache_profile paged_kv_decode_profile prefix_cache_profile kv_quant_profile gqa_decode_profile ragged_batch_profile moe_routing_profile sampler_profile logits_processor_profile sync_profile host_transfer_profile fusion_profile rope_layout_profile cuda_graph_decode spec_decode_profile multi_gpu_p2p_profile tp_allreduce_profile allocator_profile
EXERCISE_BINS = exercises/01_nvtx_range_starter exercises/01_nvtx_range_solution

.PHONY: all clean run bench exercises
all: $(BINS)

%: %.cu ../common/cuda_utils.h ../common/check.h
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDLIBS)
exercises: $(EXERCISE_BINS)
exercises/%: exercises/%.cu ../common/cuda_utils.h ../common/check.h
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDLIBS)

run: all
	@./profiling_ranges --N=1048576 --iters=1024 --repeats=10
	@echo
	@./decode_roofline --N=1024 --K=1024 --splits=4
	@echo
	@./chunked_prefill_profile --prefillMB=4 --chunks=4 --decodeN=8192 --decode_steps=8 --prefill_compute=16 --decode_compute=8
	@echo
	@./kv_cache_profile --B=2 --T=64 --H=8 --D=64 --page=16
	@echo
	@./paged_kv_decode_profile --B=1 --T=256 --H=8 --D=64 --page=16 --repeats=5
	@echo
	@./prefix_cache_profile --B=4 --prefix=16 --hit=75 --share=2 --page=16 --H=8 --D=64 --repeats=5
	@echo
	@./kv_quant_profile --B=1 --T=128 --H=4 --D=64 --repeats=5
	@echo
	@./gqa_decode_profile --B=1 --T=256 --QH=16 --GQA_KVH=4 --D=64 --repeats=5
	@echo
	@./quant_decode_profile --N=1024 --K=1024 --group=128 --repeats=5
	@echo
	@./ragged_batch_profile --Bmax=8 --active=5 --Tmax=128 --D=64 --repeats=5
	@echo
	@./moe_routing_profile --T=512 --H=256 --E=4 --repeats=5
	@echo
	@./sampler_profile --B=2 --V=50257 --repeats=20
	@echo
	@./logits_processor_profile --B=2 --V=8192 --recent=8 --bad=16 --repeats=5
	@echo
	@./sync_profile --N=65536 --steps=32
	@echo
	@./host_transfer_profile --MB=4 --chunks=4 --iters=5 --compute=32
	@echo
	@./fusion_profile --B=2 --H=1024 --repeats=10
	@echo
	@./rope_layout_profile --B=1 --T=64 --H=8 --D=64 --repeats=5
	@echo
	@./cuda_graph_decode --B=2 --H=1024 --steps=16
	@echo
	@./spec_decode_profile --N=1024 --windows=16 --draft=4 --accept=3
	@echo
	@./allocator_profile --MB=4 --iters=20 --slots=4
	@echo
	@./multi_gpu_p2p_profile --MB=16 --iters=5 --compute=64
	@echo
	@./tp_allreduce_profile --src=0 --dst=1 --MB=16 --iters=5 --compute=64

bench: all
	@./profiling_ranges --N=16777216 --iters=4096 --repeats=20
	@echo
	@./decode_roofline --N=4096 --K=4096 --splits=8
	@echo
	@./chunked_prefill_profile --prefillMB=32 --chunks=8 --decodeN=65536 --decode_steps=32 --prefill_compute=64 --decode_compute=16
	@echo
	@./kv_cache_profile --B=8 --T=512 --H=32 --D=128 --page=16
	@echo
	@./paged_kv_decode_profile --B=2 --T=2048 --H=16 --D=128 --page=16 --repeats=20
	@echo
	@./prefix_cache_profile --B=8 --prefix=128 --hit=75 --share=4 --page=16 --H=16 --D=128 --repeats=20
	@echo
	@./kv_quant_profile --B=4 --T=2048 --H=16 --D=128 --repeats=20
	@echo
	@./gqa_decode_profile --B=2 --T=2048 --QH=32 --GQA_KVH=8 --D=128 --repeats=20
	@echo
	@./quant_decode_profile --N=4096 --K=4096 --group=128 --repeats=20
	@echo
	@./ragged_batch_profile --Bmax=64 --active=37 --Tmax=2048 --D=128 --repeats=20
	@echo
	@./moe_routing_profile --T=4096 --H=1024 --E=8 --repeats=20
	@echo
	@./sampler_profile --B=16 --V=50257 --repeats=200
	@echo
	@./logits_processor_profile --B=16 --V=50257 --recent=16 --bad=32 --temperature=0.8 --penalty=1.1 --top_p=0.9 --repeats=100
	@echo
	@./sync_profile --N=1048576 --steps=256
	@echo
	@./host_transfer_profile --MB=16 --chunks=8 --iters=20 --compute=64
	@echo
	@./fusion_profile --B=16 --H=4096 --repeats=100
	@echo
	@./rope_layout_profile --B=4 --T=1024 --H=32 --D=128 --repeats=20
	@echo
	@./cuda_graph_decode --B=16 --H=4096 --steps=256
	@echo
	@./spec_decode_profile --N=4096 --windows=256 --draft=4 --accept=3
	@echo
	@./allocator_profile --MB=64 --iters=100 --slots=8
	@echo
	@./multi_gpu_p2p_profile --MB=256 --iters=20 --compute=256
	@echo
	@./tp_allreduce_profile --src=0 --dst=1 --MB=64 --iters=20 --compute=128

clean:
	rm -f $(BINS) $(EXERCISE_BINS) *.nsys-rep *.ncu-rep *.sqlite
