# Chapter 01 — 导论与环境

> 配套教程：[`docs/ch01-intro/index.html`](../../docs/ch01-intro/index.html)

## 示例

| 文件 | 说明 |
|---|---|
| `device_query.cu` | 打印 GPU 全部硬件能力（SM 数、显存、Tensor Core 代际等） |
| `bandwidth_estimate.cu` | 测量 H2D / D2H / D2D 内存拷贝带宽，对比 pageable vs pinned |

## 运行

```bash
make ARCH=sm_80 all
./device_query
./bandwidth_estimate --MB=128 --iters=10
```

## 练习

见 `exercises/`：
1. 修改 `device_query.cu`，新增打印每个 SM 上的 CUDA core 数（提示：与 compute capability 相关，要查表）。
2. 记录 pageable 与 pinned 的 H2D 带宽、GPU、CUDA 版本和传输大小；解释差异是否超过计时噪声。

- `01_cores_per_sm_starter.cu`：补全 compute capability 到每 SM CUDA core 数的映射。
- `01_cores_per_sm_solution.cu`：参考实现与设备属性检查。
