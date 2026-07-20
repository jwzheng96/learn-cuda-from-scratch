# Ch01–Ch15 质量基线审计（2026-07）

审计日期：2026-07-20

被审计内容提交：`c90e28f`（审计记录本身在后续提交中加入）

## 执行结果

| Check | Command | Result |
|---|---|---|
| 全量静态契约与单测 | `make verify` | PASS；`PASS tutorial contract (15 chapters)`；31 tests，`OK` |
| CPU reference | `clang++ -O2 -std=c++17 -DCPU_ONLY code/common/cpu_ref_demo.cpp -o /tmp/cuda_tutorial_ref && /tmp/cuda_tutorial_ref` | PASS；vec_add、gemm、softmax、attention 输出正常，进程退出 0 |
| CUDA 编译/运行 | `command -v nvcc` | **not run: nvcc unavailable on rlocal**；没有把缺少 CUDA/GPU 记作 PASS |
| 可见内容占位与旧事实 | 精确扫描 `README.md`、章节 HTML、glossary、章节 README、`reference/links.md`/`papers.md` 中的 `CH_*`、TBD、FIXME 与旧版本措辞 | PASS；模板占位符、回归测试 fixture、计划/spec 与 fact snapshot 的 “Previous wording” 历史列不属于可见课程内容，按用途排除 |

`rlocal` 是 macOS arm64 作者机。所有 CUDA 编译、kernel 正确性、Nsight 与性能数据仍需 Linux + NVIDIA validation hosts。

## 后续 GPU 验证矩阵

| Tier | Required coverage |
|---|---|
| `sm_75` / `sm_80` | 基础 kernels、边界 shape、starter/solution、stream/graph、fp16 baseline |
| `sm_90a` | TMA、WGMMA、Hopper warp specialization、FP8 路径 |
| `sm_100a` | TCGEN05、TMEM、NVFP4/MXFP4、FlashAttention-4/CuTe DSL 路径 |
| 2-GPU P2P | P2P capability、peer copy、tensor-parallel reduction、无 P2P 时的显式 skip/error 路径 |

每次 GPU 验证必须记录 GPU/SKU、driver、CUDA、编译目标、commit、命令、输入 shape、dtype、warmup/repeats、correctness tolerance 与原始结果 artifact。

## GPU banner 与 `TODO(on GPU)` 清单

以下是审计提交 `c90e28f` 后工作树中的精确位置。行号随后续编辑可能变化，文本搜索仍以 `需 GPU 验证|TODO\(on GPU\)` 为准。

- Ch01：`205–207`、`286`
- Ch04：`82–84`
- Ch05：`81–84`、`150`（banner）、`326–327`、`749–751`
- Ch06：`106`（banner）、`221–226`、`249–251`、`496–501`、`652`、`658–660`
- Ch07：`83–87`、`139–140`、`416–417`、`574–576`
- Ch08：`565–568`、`689–691`、`851–852`
- Ch09：`137–142`
- Ch10：`477–478`
- Ch11：`127–130`、`187`、`242–245`、`407`
- Ch12：`135–137`、`270–272`、`382`、`534–536`、`561`、`619–620`、`646`
- Ch13：`425–429`、`631–634`
- Ch14：`27`（banner）、`115`、`170`、`589–592`、`655–658`、`671–672`
- Ch15：`29–30`（banner）、`787–788`

这些位置只允许保留未采集的 GPU-dependent output/performance。获得真实 artifact 后，应以 `benchmarks/reports/chNN/$GPU_SLUG-$REPORT_DATE.md` 替换对应 TODO，并保留命令和环境。

## 范围结论

- 15 章均满足标准章节顺序、链接/fragment、README 文件索引和练习配对契约。
- CUDA 静态契约覆盖五字段头、硬件要求、runtime-call wrapper、紧邻 launch check，并对声明 CPU/GPU 一致性的示例要求显式 CPU/tolerance correctness pattern。
- 当前事实基线为 CUDA 13.2、CUTLASS 4.6.1/CuTe DSL、已发布 FlashAttention-4、vLLM V1。
- 无 artifact 的市场份额、云价、竞品等价和固定 speedup 已删除或改写为练习/`TODO(on GPU)`。
- Ch14 仍是 batch=1、fp32、naive attention、无 KV cache 的教学引擎；toy `--self-test` 已覆盖 tiny 单层 transformer 的 CPU/GPU final-logits 对拍，但不代表真实 GPT-2 权重端到端验证。
- Ch16 是下一实现阶段：现代 kernel 更新，覆盖 CUDA 13.2、CUTLASS 4.6/CuTe DSL、FA4、FP8/FP4 与 Hopper/Blackwell 分层示例。

审计时保留且未纳入本阶段提交的既有用户变更：`scripts/bench.sh`、`AGENTS.md`、`reference/cuda-guide-notes/`、`reference/profiling_playbook.md`、`scripts/profile_llm.sh`。
