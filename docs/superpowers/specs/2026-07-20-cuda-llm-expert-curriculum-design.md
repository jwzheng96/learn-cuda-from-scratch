# CUDA × LLM 推理专家课程升级设计

**日期：** 2026-07-20  
**状态：** 课程方向与实验组织已获用户批准，本文等待用户复核  
**范围：** 将现有 15 章 CUDA × LLM 推理教程升级为约 22 章、以 NVIDIA CUDA 全栈为主线的专家培养课程

## 1. 背景与问题

仓库已经具备 CUDA 基础、常见 LLM kernel、手写 GPT-2 和 GPU profiling 微基准，但当前内容还不能独立证明读者具备工业级推理系统能力。审计确认了以下结构性问题：

- 现有章节混合初学内容、研究前沿和零散工业经验，缺少从 kernel 到服务 SLO 的连续实验链。
- 第 14 章是 fp32、batch=1、无 KV cache 的教学 GPT-2，只能作为“跑通 Transformer forward”的里程碑，不能作为现代推理引擎终点。
- 第 15 章已有多种 profiling 微基准，但缺少真实调度器、真实流量、集群通信和服务级验收的串联。
- 现有练习数量、README 文件索引、章节标准结构和 CUDA 代码检查并未全部满足仓库自己的完成标准。
- 多处内容仍以 CUDA Programming Guide 13.1、CUTLASS 3.5 和 vLLM v0.x 为基线；FlashAttention-4 已从预告变为正式实现。
- 工业部署部分缺少 goodput、准入控制、背压、故障恢复、拓扑感知放置、跨节点 KV 传输、灰度回滚、多租户隔离和成本模型。

因此，本次升级不是为现有章节追加名词，而是建立一条可验证的专家培养路径。

## 2. 目标

完成升级后，读者应能独立回答并用证据验证以下五类问题：

1. 一个 CUDA kernel 为什么慢，瓶颈位于计算、内存、同步、占用率还是 launch。
2. 一个 LLM 请求为什么慢，时间消耗位于排队、prefill、decode、KV、通信还是采样。
3. 一个推理服务为什么违反 TTFT、ITL/TPOT 或 goodput SLO。
4. 一个多 GPU 或多节点集群为什么浪费算力、发生通信阻塞或出现尾延迟。
5. 应该修改 kernel、调度器、并行策略、KV 架构、容量还是部署拓扑，以及如何安全回滚。

课程必须继续面向“有扎实 C/C++ 基础、零 GPU 经验”的中文读者。代码标识符和行内注释保持英文。

## 3. 非目标

- 不把教程改成仅会调用 vLLM、TensorRT-LLM 或 Kubernetes 的运维手册。
- 不追求在教学代码中重写完整的商业推理框架。
- 不为所有硬件提供相同的高级实验；Hopper 和 Blackwell 专属功能必须显式标注最低架构。
- 不使用未经目标 GPU 实测的虚构性能数字。
- 不引入 CMake 或前端框架；现有 Makefile 和静态 HTML 约定保持不变。
- 不把 cuBLAS、CUTLASS、NCCL 等库作为“手写 kernel”的替代品；它们用于基线、对照和生产决策。

## 4. 课程架构

### Part A · CUDA 基础（Ch1–4）

保留导论、Hello CUDA、线程模型和 GPU 架构。修正版本、硬件规格和章节结构，补齐错误模型、compute-sanitizer、架构能力检测及练习。

### Part B · Kernel 工程（Ch5–8）

保留内存、tile、reduction、异步和 profiling 主线。强化 memory pool、CUDA Graph、barrier/pipeline、TMA、cluster、Green Context 和可重复 benchmark。

### Part C · LLM 算子（Ch9–13）

保留 GEMM、Norm、Attention、FlashAttention 和 LLM 零件。升级到 CUDA 13.2、CUTLASS 4.6/CuTe DSL、FlashAttention-4、FP8/NVFP4/MXFP4、TMEM、TCGEN05、现代 KV 和 speculative decoding。

### Part D · 推理引擎（Ch14–16）

- Ch14 保留为教学 GPT-2 里程碑。
- Ch15 从附录提升为必修的 GPU profiling 桥梁。
- Ch16 新建现代 Llama 类推理引擎基线。

### Part E · 工业推理系统（Ch17–21）

覆盖服务指标、调度与 KV、多 GPU/MoE、P/D 解耦和生产运维。

### Part F · 毕业项目（Ch22）

读者部署并验收一个可压测、可观测、可故障注入、可容量规划的推理服务。

## 5. 新增章节设计

### Ch16 · 现代 LLM 推理引擎

**职责：** 把 Ch9–13 的算子集成为现代、可继续扩展的推理引擎。

**核心内容：**

- Llama 类 block：RMSNorm、RoPE、GQA、SwiGLU。
- fp16/bf16 权重和 activation，fp32 accumulator。
- 分离的 prefill 与 decode 路径。
- 每层 KV cache、batch 大于 1、ragged sequence metadata。
- paged KV 接口和稳定地址的 workspace。
- CUDA Graph shape bucket。
- 与 CPU reference、逐层 golden tensor 和最终 logits 对拍。

**边界：** Ch16 不自行实现 HTTP、分布式路由或自动扩缩容；这些属于 Ch17–21。

### Ch17 · 服务性能模型与 SLO

**职责：** 建立从 kernel 延迟到服务 SLO 的量化模型。

**核心内容：**

- TTFT、ITL/TPOT、E2E latency、throughput、goodput、tokens/GPU 和 tokens/$。
- ISL、OSL、并发、请求到达率和 prefix overlap 分布。
- open-loop 与 closed-loop 压测差异。
- constant、Poisson、Gamma 和 burst arrival。
- 排队、饱和点、尾延迟和 coordinated omission。
- workload trace 格式、回放与实验元数据。

**产出：** 一个可复现 load generator、trace schema 和容量报告模板。

### Ch18 · 调度器与 KV 内存系统

**职责：** 解释现代单实例推理服务如何共享 GPU 和 HBM。

**核心内容：**

- continuous batching 与 token-budget scheduler。
- chunked prefill、decode priority、fairness 和 starvation。
- admission control、backpressure、取消、超时与请求抢占。
- paged KV block allocator、prefix cache、alias、eviction 和 fragmentation。
- active request compaction、length bucket 和 graph bucket。
- CPU 离散事件模拟与 Ch16 GPU 引擎回放。

**边界：** 不在本章引入跨节点 KV；跨节点属于 Ch20。

### Ch19 · 多 GPU 与 MoE 推理

**职责：** 让读者能根据模型和拓扑选择、实现并诊断并行策略。

**核心内容：**

- TP、PP、EP、context parallel、attention/data parallel 的适用条件。
- NCCL all-reduce、reduce-scatter、all-gather、all-to-all 和 P2P。
- rank placement、NVLink、PCIe、InfiniBand、RoCE 和 NUMA。
- communication/compute overlap 与 memory synchronization domain。
- MoE token dispatch、expert placement、grouped GEMM 和 DeepEP 思路。
- NCCL 非阻塞错误、RAS、communicator abort/shrink 和 hang runbook。
- NVSHMEM 的 GPU-initiated communication 作为进阶实验。

### Ch20 · Prefill/Decode 解耦与分布式 KV

**职责：** 解释并验证大规模推理中的 KV 数据面。

**核心内容：**

- aggregated、disaggregated 和 conditional disaggregation。
- prefill/decode 独立并行度和独立扩缩容。
- KV-aware routing 与负载、缓存命中之间的权衡。
- NIXL memory registration、metadata、async transfer 和 backend 选择。
- UCX、GPUDirect RDMA、NVLink、TCP fallback 的识别与基准。
- HBM、DRAM、NVMe 和远端存储的多级 KV cache。
- model、dtype、block size、KV layout 不一致时的失败处理。

### Ch21 · 生产运维、可靠性与成本

**职责：** 将 CUDA 推理进程变成可长期运行的生产服务。

**核心内容：**

- Kubernetes 推理部署、拓扑感知放置和 gang scheduling。
- Prometheus、Grafana、OpenTelemetry、DCGM 与请求级指标。
- CUPTI Activity、Range Profiling、PM Sampling 的线上低开销观测。
- readiness、warmup、graceful draining、worker crash 和请求迁移。
- 过载保护、限流、配额、多租户隔离和安全边界。
- canary、性能/质量双门禁、回滚与兼容性矩阵。
- GPU 数量、显存、功耗、机时、利用率和 tokens/$ 容量模型。

### Ch22 · 工业级毕业项目

**职责：** 用一套完整证据证明读者达到专家入门水平。

**任务：**

1. 选择真实模型和 NVIDIA GPU 目标。
2. 部署一个主流推理引擎，并将 Ch16 手写引擎作为关键路径对照。
3. 定义 TTFT、ITL 和 goodput SLO。
4. 回放短/长 prompt、共享 prefix、长 decode、突发流量和多租户流量。
5. 采集 Nsight、CUPTI、DCGM、Prometheus 和请求指标。
6. 定位一个真实瓶颈并实施一个可解释优化。
7. 执行 worker crash、OOM、网络降级和过载故障注入。
8. 提交架构图、容量表、dashboard、runbook、质量回归和复盘报告。

## 6. NVIDIA CUDA 全栈映射

| 层级 | 主线知识 | 教学与生产工具 |
|---|---|---|
| CUDA 编程模型 | stream、event、allocator、graph、barrier、TMA、cluster、Green Context | CUDA Runtime/Driver 13.2 |
| Kernel 工程 | MMA、WGMMA、TMEM、TCGEN05、NVFP4/MXFP4、FA4 | PTX、cuBLASLt、CUTLASS 4.6、CuTe DSL |
| 多 GPU 通信 | collective、P2P、GPU 发起通信、通信计算融合 | NCCL 2.30、NVSHMEM 3.7 |
| 分布式 KV | HBM/DRAM/storage 注册、RDMA、异步传输 | NIXL、UCX、GPUDirect RDMA |
| 推理运行时 | overlap、KV 管理、P/D 解耦、路由 | TensorRT-LLM、NVIDIA Dynamo |
| 性能证据 | timeline、roofline、stall、在线采样 | Nsight Systems/Compute、CUPTI |
| 集群运维 | GPU/NVSwitch 健康、ECC、Xid、功耗、诊断 | DCGM、DCGM Exporter |

vLLM 和 SGLang 继续作为主流开源对照，用于解释通用机制和避免将课程变成单一框架教程。NVIDIA 栈是主要实现和诊断路径。

## 7. 四层实验闭环

Ch9–22 的性能与系统核心主题必须包含以下四层；Ch1–8 按主题复杂度采用其中适用的层级。任何章节都不能只写概念介绍。

### 7.1 从零实现

- 自包含 CUDA C++ 示例。
- CPU reference 和显式 `allclose`。
- 记录 FLOPs、HBM 字节、workspace、同步与数值精度假设。

### 7.2 NVIDIA 基线

- 与适用的 cuBLASLt、CUTLASS/CuTe、NCCL、NVSHMEM 或 NIXL 路径比较。
- 比较结果必须包含正确性、延迟、带宽/吞吐、显存和实现复杂度。

### 7.3 引擎集成

- 将改动接入 Ch16 引擎或真实开源引擎。
- 分别标记 prefill、decode、KV、communication 和 sampler ranges。
- 解释微基准收益如何传播或未传播到端到端。

### 7.4 服务验收

- 使用固定 workload schema 和随机种子。
- 报告 TTFT、ITL/TPOT、goodput、显存、功耗和 tokens/$。
- 保存实验元数据、trace、指标、质量结果和回滚条件。

## 8. 仓库结构

现有 `code/chNN_xxx/` 与 `docs/chNN-xxx/` 约定保持不变。新增：

```text
benchmarks/
  workloads/       # 合成 workload 与匿名 trace schema
  loadgen/         # open-loop / closed-loop load generator
  reports/         # SLO、goodput、容量和实验报告模板

deploy/
  docker/          # 单机复现环境
  kubernetes/      # aggregated、disaggregated、MoE 配置
  monitoring/      # Prometheus rules、Grafana dashboard
  chaos/           # crash、OOM、网络降级、过载实验

reference/runbooks/
  nccl-hang.md
  gpu-xid.md
  kv-transfer-slow.md
  overload.md
  rollout-rollback.md
```

新章节仍须包含 CUDA 代码。Python、YAML 和 dashboard 只承担流量、编排、分析和观测职责。

## 9. 数据流与组件边界

工业实验使用统一请求流：

```text
workload/loadgen
    -> gateway/admission
    -> KV-aware router
    -> scheduler
    -> prefill worker
    -> KV transfer/cache
    -> decode worker
    -> sampler/streaming response
```

观测流与请求流分离：

```text
CUDA/NCCL/NIXL events
    -> NVTX/CUPTI/DCGM/engine metrics
    -> Prometheus/OpenTelemetry
    -> dashboard/SLO evaluator
    -> capacity and incident report
```

每个组件必须有明确输入、输出、所有权和失败语义。控制面不得在 token hot path 执行阻塞 I/O；KV metadata 交换不得混入大块 KV payload 数据面。

## 10. 失败处理与工业案例

教程必须覆盖正常路径和失败路径：

- CUDA Graph 因动态地址、shape 或 capture-unsafe API 失效。
- allocator 或 workspace 热路径造成同步和尾延迟。
- prefix cache 命中但复制 KV payload，TTFT 没有下降。
- KV pool 用尽后的排队、拒绝和回收。
- client 取消后 slot 与 KV block 未及时释放。
- NCCL rank 卡死、collective 次序不一致、异步错误和 communicator 恢复。
- RDMA、GPUDirect 或 memory registration 失败并退化到 host staging/TCP。
- P/D worker 的模型、dtype、page size 或 KV layout 不一致。
- scale-down 未 draining 导致在途请求失败。
- GPU Xid、ECC、NVLink/NVSwitch fabric 错误和降频。
- 平均延迟正常但 p99 或 goodput 已违反 SLO。

每个案例必须包含症状、最小复现、观测证据、根因、修复、回滚和预防性监控。

## 11. 硬件分级

| 路径 | 目标硬件 | 可完成内容 |
|---|---|---|
| 基础 | T4、Ampere 或更新 | 通用 CUDA、教学引擎、服务指标、调度模拟和单实例实验 |
| Hopper | H100/H200 | TMA、WGMMA、FP8、warp specialization |
| Blackwell | B200/B300 | TMEM、TCGEN05、NVFP4、CTA-pair MMA、FA4 |
| 多 GPU | 同节点至少 2 GPU | NCCL collective、P2P、TP/EP 基础 |
| 多节点 | 至少 2 节点和 RDMA 网络 | NIXL、GPUDirect RDMA、P/D 解耦和故障恢复 |

每个示例顶部和 HTML 警告条必须写明最低 compute capability、CUDA 版本、GPU 数量和网络要求。

## 12. 验证策略

### 12.1 静态文档门禁

- 所有章节包含十个标准部分并保持规定顺序。
- prev/next、代码链接、锚点和术语表链接有效。
- 首页、README、章节数和完成状态一致。
- README 索引每一个主示例、练习、solution 和 benchmark。
- 时效性表格注明“核验日期”和权威来源。

### 12.2 CUDA 代码门禁

- 顶部注释包含学习目标、参数、预期输出、HTML 锚点和硬件要求。
- 每个 CUDA API 使用 `CUDA_CHECK`。
- 每次 kernel launch 后执行 `KERNEL_CHECK`。
- 非平凡 kernel 有 CPU reference、边界 shape、随机 shape 和 `allclose`。
- 数值近似、量化和 speculative decoding 有质量或接受率回归。
- GPU 代码通过 compute-sanitizer 的 memcheck；涉及 race 的示例增加 racecheck/synccheck。

### 12.3 架构分级验证

- 通用路径至少验证 sm_75 或 sm_80。
- Hopper-only 路径验证 sm_90a。
- Blackwell-only 路径验证 sm_100a 或对应实际目标。
- 不可在当前环境验证的结果使用 `⚠️ 需 GPU 验证` 和 `TODO(on GPU)`，不得填入推测数值。

### 12.4 服务与集群门禁

- load generator 同时支持 open-loop 和 closed-loop。
- 每个性能结论保存 workload、模型、版本、GPU、拓扑、ISL/OSL、并发和随机种子。
- 优化必须报告 before/after 的 p50/p95/p99、goodput、显存、功耗和质量。
- 多 GPU 结论记录 NCCL/NIXL/UCX 版本、rank placement 和物理拓扑。
- 故障实验验证系统是否拒绝、排队、重试、迁移或恢复，不能只验证正常吞吐。

## 13. 性能数据规则

- 教程不公布来源不明或不可复现的百分比。
- 官方性能数字必须标明原始链接、硬件、精度、稀疏性和 workload。
- 仓库实测数字必须保存命令、commit、环境元数据和原始结果。
- 不跨 GPU、dtype、batch、ISL/OSL 或并发直接比较结果。
- 单 kernel 加速必须说明端到端收益占比。
- 量化、KV 压缩、近似 attention 和 speculative decoding 必须同时报告质量代价。

## 14. 事实更新策略

课程采用“稳定原理 + 有日期的技术快照”：

- CUDA 编程模型、算法推导和性能分析方法作为稳定层。
- GPU 规格、工具版本、框架能力和推荐栈作为快照层，必须写核验日期。
- 优先使用 NVIDIA 官方文档、论文和项目官方仓库。
- `reference/links.md` 与 `reference/papers.md` 保持 append-only。
- 每次重大 CUDA、CUTLASS、NCCL、TensorRT-LLM 或 Dynamo 更新后执行术语和版本扫描。

本设计采用的 2026-07 快照包括 CUDA Programming Guide 13.2、CUTLASS 4.6/CuTe DSL、NCCL 2.30 和 NVSHMEM 3.7；实施时仍需重新核验。

## 15. 分阶段交付

本项目跨越多个独立子系统，不能使用一个巨型实施计划。按以下顺序分别执行 spec → plan → implementation → verification：

1. **质量与事实基线：** 修复 Ch1–15 结构、代码规范、练习索引、虚构数字和过时版本。
2. **现代 kernel 更新：** CUDA 13.2、CUTLASS 4.6/CuTe DSL、FA4、FP8/FP4、Hopper/Blackwell 分级。
3. **Ch16 现代引擎：** 建立后续所有系统实验依赖的可测试引擎。
4. **Ch17–18 服务与调度：** workload、SLO、scheduler 和 KV allocator。
5. **Ch19 多 GPU/MoE：** NCCL、NVSHMEM、拓扑和故障恢复。
6. **Ch20 P/D 与分布式 KV：** NIXL、RDMA、KV routing 和多级 cache。
7. **Ch21 生产运维：** observability、autoscaling、reliability、security 和 cost。
8. **Ch22 毕业项目：** 端到端部署、压测、优化和故障演练。
9. **全课程审计：** 导航、链接、术语、构建、测试、硬件矩阵和完成状态。

每一阶段都必须产生独立可审查、可验证的交付物；后续阶段不得用文字假装前置代码已经完成。

## 16. 最终完成标准

只有同时满足以下条件，整个升级目标才算完成：

1. 22 章均符合章节结构与导航约定。
2. Ch1–15 的事实、代码规范、README 和练习缺口已修复。
3. Ch16 的现代推理引擎通过 CPU/GPU 正确性回归。
4. Ch17–21 各有可运行实验、失败案例和生产 runbook。
5. Ch22 可从部署走到压测、观测、优化、故障注入和容量报告。
6. NVIDIA CUDA 全栈知识在每章体现为代码、工具证据或生产决策，不停留在名词表。
7. 所有性能数字可追溯；未实测数字明确保留 `TODO(on GPU)`。
8. 基础、Hopper、Blackwell、多 GPU 和多节点路径的硬件要求清晰。
9. 最终审计逐项证明用户提出的“前沿更新、工业经验和专家培养”已经实现。

## 17. 权威参考

- CUDA Programming Guide 13.2: <https://docs.nvidia.com/cuda/cuda-programming-guide/>
- CUTLASS 4.6 and CuTe DSL: <https://docs.nvidia.com/cutlass/latest/>
- FlashAttention-4: <https://arxiv.org/abs/2603.05451>
- NCCL documentation: <https://docs.nvidia.com/deeplearning/nccl/>
- NVSHMEM documentation: <https://docs.nvidia.com/nvshmem/>
- NIXL: <https://github.com/ai-dynamo/nixl>
- TensorRT-LLM: <https://nvidia.github.io/TensorRT-LLM/>
- NVIDIA Dynamo: <https://docs.nvidia.com/dynamo/>
- CUPTI: <https://docs.nvidia.com/cupti/>
- DCGM: <https://docs.nvidia.com/datacenter/dcgm/latest/>
- vLLM V1: <https://docs.vllm.ai/en/latest/usage/v1_guide/>
