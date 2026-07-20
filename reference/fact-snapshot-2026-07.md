# 事实快照：2026-07

核验日期：2026-07-20。表中版本是课程写作基线，不代表对未来版本的兼容承诺；硬件峰值必须连同数据类型以及 dense/sparse 口径阅读。

| Topic | Previous wording | 2026-07 wording | Primary source | Affected files |
|---|---|---|---|---|
| CUDA guide | Programming Guide v13.1；旧 `/cuda-c-programming-guide/` 路径 | CUDA Programming Guide 13.2（核验：2026-07-20）；按命名章节引用，不沿用旧版章节号 | [CUDA 13.2 文档](https://docs.nvidia.com/cuda/archive/13.2.0/)、[现行 Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) | Ch01–Ch14、`reference/links.md` |
| CUTLASS / CuTe | CUTLASS 3.5+；“全面用 CuTe DSL 重写” | CUTLASS 4.6.1 / CuTe DSL（2026-07 快照）；C++ template API 与 Python CuTe DSL 是并存的两条路径 | [CUTLASS overview](https://docs.nvidia.com/cutlass/latest/overview.html)、[changelog](https://docs.nvidia.com/cutlass/latest/CHANGELOG.html) | Ch02、Ch04–Ch06、Ch09、Ch10 |
| FlashAttention-4 | “FA v4 预告”“预期 2025 末”与 RFC 跟踪 | 2026-03 论文已发布；面向 Blackwell 的 fully asynchronous MMA、larger tiles、软件指数/条件 rescale、TMEM 与 2-CTA MMA；本仓库性能仍为 `TODO(on GPU)` | [FlashAttention-4 paper](https://arxiv.org/abs/2603.05451) | Ch12、`reference/papers.md` |
| vLLM | 把 vLLM 0.3/0.6/0.7 当作当前版本 | 使用 vLLM V1；unified scheduler 在固定 token budget 下统一调度 prompt/output token；V0 只作历史说明 | [vLLM V1 guide](https://docs.vllm.ai/en/latest/usage/v1_guide/) | Ch12–Ch14 |
| Blackwell / Blackwell Ultra | B100/B200 合并成 192 GB；B300 标为未来 | B200 180 GB HBM3e；GB200 每 GPU 186 GB（Superchip 两 GPU 共 372 GB）；B300 288 GB HBM3e；各自独立列示 | [B200 tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/)、[GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)、[HGX components](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html) | Ch01、Ch04、Ch05、Ch09、Ch14、Ch15 |
| NCCL | 无日期化生产工具快照 | NCCL 2.30 系列（快照时官方页为 2.30.7），用于 topology-aware collectives | [NCCL documentation](https://docs.nvidia.com/deeplearning/nccl/) | `reference/links.md` |
| NVSHMEM | 仅泛称 NVSHMEM | NVSHMEM 3.7；核验其 CUDA 13.2、Blackwell 与 NCCL 2.30.4 兼容表 | [NVSHMEM 3.7 release notes](https://docs.nvidia.com/nvshmem/release-notes-install-guide/release-notes/release-3700.html) | Ch12、`reference/links.md` |
| CUPTI | 只列旧 Profiling API | CUDA 13.2 使用 Range Profiling API；旧 Profiling API 自 CUDA 13.0 起 deprecated | [CUPTI](https://docs.nvidia.com/cupti/index.html)、[Range Profiling API](https://docs.nvidia.com/cupti/api/group__CUPTI__RANGE__PROFILER__API.html) | Ch15、glossary、`reference/links.md` |
| Production inference stack | 零散列出推理引擎 | 快照索引加入 TensorRT-LLM、NVIDIA Dynamo、NIXL、vLLM V1；这里只建立导航，不宣称课程已实现其全部能力 | [TensorRT-LLM](https://docs.nvidia.com/tensorrt-llm/index.html)、[Dynamo](https://docs.nvidia.com/dynamo/)、[NIXL](https://github.com/ai-dynamo/nixl/blob/main/docs/nixl.md) | Ch14–Ch15、`reference/links.md` |
| Ch14 limitations | 容易被理解为可替代生产引擎 | Capstone 仍是 batch=1、fp32、naive attention、无 KV cache、每步重算的教学实现；`--self-test` 使用 tiny deterministic weights 对 embedding、LayerNorm、causal attention、MLP、residual、final norm 与 final logits 做 CPU/GPU 对拍，但不等于完整 GPT-2 权重验证 | [本仓库 `mini_llm.cu`](../code/ch14_mini_llm/mini_llm.cu)、[Ch14 README](../code/ch14_mini_llm/README.md) | Ch14、Ch14 README |

## 性能证据清理

2026-07-20 的 36 条 `FACT_PERF_EVIDENCE` 库存按四类处理：

| Action | 本轮规则 | 处理结果 |
|---|---|---|
| official | 只在同一 evidence scope 内含一手链接、且明确硬件/dtype/dense-sparse 口径时保留 | T4/Blackwell 等规格只在官方链接上下文保留；论文数字不冒充本仓库结果 |
| measured | 必须同时有命令、GPU/软件/workload 和 `benchmarks/reports/chNN/<gpu>-<date>.md` | 当前没有合格 artifact，因此未保留任何仓库自称实测的性能数字 |
| exercise | 改写成学习者需要记录环境、命令、正确性和计时噪声的测量问题 | pageable/pinned copy、vectorized load、pipeline、cuBLAS 对比等改为练习 |
| remove | 无 artifact 或不能保证同口径时，改为机制解释或 `TODO(on GPU)` | 删除固定加速比、市场份额、经验阈值和跨硬件吞吐承诺 |
