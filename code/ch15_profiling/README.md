# Chapter 15 — GPU Profiling for LLM Inference

> 面向工业推理优化的 profiling 练习：NVTX / Nsight Systems / Nsight Compute / roofline / KV cache layout。

## 文件

- `profiling_ranges.cu` — 用 NVTX + `cudaProfilerStart/Stop` 标注 memory-bound 与 compute-bound kernel。
- `decode_roofline.cu` — 用 LLM decode 阶段的 GEMV 形状演示 roofline、split-K、带宽上限。
- `chunked_prefill_profile.cu` — 对比 monolithic prefill、chunked prefill 与高优先级 decode 的 timeline。
- `quant_decode_profile.cu` — 对比 fp32、W8A16、W4A16 decode GEMV 的权重字节、scale 字节和 dequant 成本。
- `kv_cache_profile.cu` — 对比 BHSD / BSHD / paged KV cache 写入布局对带宽与 coalescing 的影响。
- `paged_kv_decode_profile.cu` — 对比 contiguous KV、paged ordered block table 与 fragmented paged KV decode scan。
- `prefix_cache_profile.cu` — 对比 prefix cache miss 重算、paged block table alias 命中与复制命中 KV block 的代价。
- `kv_quant_profile.cu` — 对比 fp32 KV cache scan 与 int8 KV cache scan 的字节、scale 读取和 dequant 成本。
- `gqa_decode_profile.cu` — 对比 MHA / GQA / MQA decode KV scan 的 KV head 数、字节和带宽。
- `ragged_batch_profile.cu` — 对比 padded Bmax/Tmax scan、masked ragged scan 与 active request compaction。
- `moe_routing_profile.cu` — 对比 MoE expert fixed-capacity padding 与 compact token routing。
- `sampler_profile.cu` — profile logits argmax、softmax stats 与 top-k 风格 vocab scan。
- `logits_processor_profile.cu` — 对比 logits processor 拆分小 kernel、fused processor 与 top-p cutoff。
- `sync_profile.cu` — 对比每 step 同步、阻塞 token 回读、batched async token 回读。
- `host_transfer_profile.cu` — 对比 pageable/pinned host buffer、H2D/D2H roundtrip 与 copy/compute overlap。
- `fusion_profile.cu` — 对比 residual + RMSNorm + quant 拆分小 kernel 与 fused kernel。
- `rope_layout_profile.cu` — 对比 RoPE 后转 layout、fused RoPE+layout 与 sin/cos LUT 路径。
- `cuda_graph_decode.cu` — 对比 decode 小 kernel 串的 eager launch loop 与 CUDA Graph replay。
- `spec_decode_profile.cu` — 对比 target-only decode 与 speculative verify batch 的 launch 数、accept rate 和浪费 work。
- `allocator_profile.cu` — 对比 hot-path `cudaMalloc/cudaFree`、预分配 workspace pool 与 `cudaMallocAsync`。
- `multi_gpu_p2p_profile.cu` — 用 CUDA runtime profile 多 GPU peer copy、NVLink/PCIe P2P 与 compute overlap。
- `tp_allreduce_profile.cu` — 用纯 CUDA Runtime 模拟 2-GPU tensor parallel all-reduce、双向 P2P 与 compute overlap。

## 编译

```bash
make ARCH=sm_80          # A100 / A800
make ARCH=sm_89          # RTX 4090 / L40S
make ARCH=sm_90a         # H100 / H200, if profiling Hopper-only kernels
make NVTX=0              # 如果环境缺少 libnvToolsExt
```

## 运行

```bash
make run
make bench
```

## Nsight Systems

```bash
nsys profile --stats=true \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o profiling_ranges \
  ./profiling_ranges --N=16777216 --iters=4096 --repeats=20

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o chunked_prefill_profile \
  ./chunked_prefill_profile --prefillMB=32 --chunks=8 --decodeN=65536 --decode_steps=32 --prefill_compute=64 --decode_compute=16

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o sync_profile \
  ./sync_profile --N=1048576 --steps=256

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o host_transfer_profile \
  ./host_transfer_profile --MB=16 --chunks=8 --iters=20 --compute=64

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o ragged_batch_profile \
  ./ragged_batch_profile --Bmax=64 --active=37 --Tmax=2048 --D=128 --repeats=20

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o gqa_decode_profile \
  ./gqa_decode_profile --B=2 --T=2048 --QH=32 --GQA_KVH=8 --D=128 --repeats=20

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o prefix_cache_profile \
  ./prefix_cache_profile --B=8 --prefix=128 --hit=75 --share=4 --page=16 --H=16 --D=128 --repeats=20

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o paged_kv_decode_profile \
  ./paged_kv_decode_profile --B=2 --T=2048 --H=16 --D=128 --page=16 --repeats=20

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o kv_quant_profile \
  ./kv_quant_profile --B=4 --T=2048 --H=16 --D=128 --repeats=20

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o moe_routing_profile \
  ./moe_routing_profile --T=4096 --H=1024 --E=8 --repeats=20

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o fusion_profile \
  ./fusion_profile --B=16 --H=4096 --repeats=100

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o logits_processor_profile \
  ./logits_processor_profile --B=16 --V=50257 --recent=16 --bad=32 --temperature=0.8 --penalty=1.1 --top_p=0.9 --repeats=100

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o rope_layout_profile \
  ./rope_layout_profile --B=4 --T=1024 --H=32 --D=128 --repeats=20

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o cuda_graph_decode \
  ./cuda_graph_decode --B=16 --H=4096 --steps=256

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o spec_decode_profile \
  ./spec_decode_profile --N=4096 --windows=256 --draft=4 --accept=3

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o allocator_profile \
  ./allocator_profile --MB=64 --iters=100 --slots=8

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o multi_gpu_p2p \
  ./multi_gpu_p2p_profile --src=0 --dst=1 --MB=256 --iters=20 --compute=256

nsys profile --stats=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o tp_allreduce_profile \
  ./tp_allreduce_profile --src=0 --dst=1 --MB=64 --iters=20 --compute=128
```

打开 `.nsys-rep`，先看 CPU launch 间隙、stream 是否空闲、copy engine / NVLink / PCIe row 是否和 compute overlap，NVTX range 是否覆盖到目标区间。

## Nsight Compute

```bash
ncu --set full \
  --kernel-name 'regex:gemv_.*' \
  --force-overwrite \
  -o decode_roofline \
  ./decode_roofline --N=4096 --K=4096 --splits=8

ncu --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section Occupancy \
  --kernel-name 'regex:gemv_(fp32|q8|q4).*' \
  --force-overwrite \
  -o quant_decode_profile \
  ./quant_decode_profile --N=4096 --K=4096 --group=128 --repeats=20

ncu --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section Occupancy \
  --kernel-name 'regex:fill_.*' \
  -o kv_cache_profile \
  ./kv_cache_profile --B=8 --T=512 --H=32 --D=128 --page=16

ncu --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section Occupancy \
  --kernel-name 'regex:(contiguous_scan|paged_scan).*' \
  -o paged_kv_decode_profile \
  ./paged_kv_decode_profile --B=2 --T=2048 --H=16 --D=128 --page=16 --repeats=20

ncu --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section Occupancy \
  --kernel-name 'regex:(fill_no_cache|alias_hit|fill_miss|copy_hit).*' \
  -o prefix_cache_profile \
  ./prefix_cache_profile --B=8 --prefix=128 --hit=75 --share=4 --page=16 --H=16 --D=128 --repeats=20

ncu --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section Occupancy \
  --kernel-name 'regex:kv_scan_(fp32|q8).*' \
  -o kv_quant_profile \
  ./kv_quant_profile --B=4 --T=2048 --H=16 --D=128 --repeats=20

ncu --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section Occupancy \
  --kernel-name 'regex:decode_kv_.*' \
  -o ragged_batch_profile \
  ./ragged_batch_profile --Bmax=64 --active=37 --Tmax=2048 --D=128 --repeats=20

ncu --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section Occupancy \
  --kernel-name 'regex:grouped_kv_decode_scan.*' \
  -o gqa_decode_profile \
  ./gqa_decode_profile --B=2 --T=2048 --QH=32 --GQA_KVH=8 --D=128 --repeats=20

ncu --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section Occupancy \
  --kernel-name 'regex:(padded|compact)_.*' \
  -o moe_routing_profile \
  ./moe_routing_profile --T=4096 --H=1024 --E=8 --repeats=20

ncu --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section Occupancy \
  --kernel-name 'regex:sampler_.*' \
  -o sampler_profile \
  ./sampler_profile --B=16 --V=50257 --repeats=200

ncu --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section Occupancy \
  --kernel-name 'regex:(temperature|repetition|bad_words|fused_logits|top_p).*' \
  -o logits_processor_profile \
  ./logits_processor_profile --B=16 --V=50257 --recent=16 --bad=32 --temperature=0.8 --penalty=1.1 --top_p=0.9 --repeats=100

ncu --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section Occupancy \
  --kernel-name 'regex:(residual_add|rmsnorm|row_absmax|quantize|fused_residual).*' \
  -o fusion_profile \
  ./fusion_profile --B=16 --H=4096 --repeats=100

ncu --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section Occupancy \
  --kernel-name 'regex:(rope_sincos|bshd_to_bhsd|fused_rope).*' \
  -o rope_layout_profile \
  ./rope_layout_profile --B=4 --T=1024 --H=32 --D=128 --repeats=20

ncu --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section Occupancy \
  --kernel-name 'regex:(target_only|spec_verify|compact_accepted).*' \
  -o spec_decode_profile \
  ./spec_decode_profile --N=4096 --windows=256 --draft=4 --accept=3
```

重点指标：

- `gpu__time_duration.sum`：kernel 实际耗时。
- `sm__throughput.avg.pct_of_peak_sustained_elapsed`：SM 接近峰值的比例。
- `dram__throughput.avg.pct_of_peak_sustained_elapsed`：HBM 接近峰值的比例。
- `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum`：shared memory bank conflict。
- `smsp__sass_average_branch_targets_threads_uniform.pct`：分支一致性。
- `sass__inst_executed_register_spilling`：寄存器溢出导致 local memory 访问。

macOS arm64 本机没有 NVIDIA GPU，不要在本机执行 `make`；放到 Linux + NVIDIA GPU、Colab T4/A100 或服务器节点上运行。

## 练习

- `01_nvtx_range_starter.cu`：补全 kernel，并区分 warmup 与 measured 区间。
- `01_nvtx_range_solution.cu`：用独立 NVTX ranges 标注预热和正式测量。
