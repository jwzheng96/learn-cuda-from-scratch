# Chapter 04 — GPU 硬件架构

| 文件 | 说明 |
|---|---|
| `warp_divergence.cu` | warp-uniform vs warp-divergent 分支的耗时对比 |
| `occupancy_probe.cu` | 调用 occupancy API 看 block / shared mem / 寄存器约束 |

```bash
make ARCH=sm_80 run
```

教程：[`docs/ch04-arch/index.html`](../../docs/ch04-arch/index.html)

## 练习

- `01_warp_branch_layout_starter.cu`：重排 branch predicate，降低 warp divergence。
- `01_warp_branch_layout_solution.cu`：对比分散与按 warp 分组布局的正确性和耗时。
