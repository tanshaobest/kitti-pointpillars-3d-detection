# W6：学习率与训练预算受控实验

日期：2026-12-20

## 设计

在 A30 全增强配置上，只改一个因素，验证“更小学习率”和“更长训练”能否改善结果。
数据、网络、batch size 4、随机种子（`--fix_random_seed`，内部 seed 666）、
评估器和官方 val 3769 帧均保持不变。

| 运行 | 相对 A30 的改动 | 学习率 | epochs | 三类均值（3D Moderate） |
|---|---|---:|---:|---:|
| A30 | baseline | 0.003 | 30 | 54.46 |
| `tune_lr001_e30` | 学习率降为 1/3 | 0.001 | 30 | 52.01 |
| `tune_lr003_e60` | 训练加倍 | 0.003 | 60 | 54.13 |

## 主结果：3D AP_R40 Moderate（%）

| 运行 | Car | Pedestrian | Cyclist | 三类均值 | Δ vs A30 |
|---|---:|---:|---:|---:|---:|
| **A30** | **69.88** | **38.43** | **55.06** | **54.46** | — |
| `tune_lr001_e30` | 69.30 | 33.76 | 52.96 | 52.01 | −2.45 |
| `tune_lr003_e60` | **70.42** | 40.49 | 51.48 | 54.13 | −0.33 |

完整 3D/BEV Easy/Moderate/Hard 见 [`reports/W6_tuning_metrics.json`](W6_tuning_metrics.json)。

![W6 学习率和训练预算对比](../figures/w6_tuning_3d_ap_r40.png)

## 观察

1. **降低学习率没有收益**：LR 0.003→0.001 后，Car −0.58、Pedestrian −4.67、
   Cyclist −2.10，三类均值 −2.45。至少在这一预算下，0.003 更合适。
2. **60 epochs 对 Car 有小幅提高**：Car 3D Moderate 69.88→70.42（+0.54），
   Pedestrian 38.43→40.49（+2.06）；但 Cyclist 55.06→51.48（−3.58），
   三类均值 54.46→54.13（−0.33）。
3. 60 epochs 的 Car 提升只有 **+0.54 AP**，单 seed 下不能排除波动，
   且与 Cyclist 的下降存在取舍；目前只能把“60 epochs”作为 B 的候选，不能直接宣称改进。
4. 这说明“加训练时长”不保证全面提升；后续 B 需要重复 seed 验证，
   同时不能只挑一个类别的正差值。主指标仍是 Car 3D AP_R40 Moderate，
   但三类与均值需要一并报告。

## 复现

配置见 [`configs/tuning/`](../configs/tuning)，生成器为
[`tools/make_tuning_configs.py`](../tools/make_tuning_configs.py)，云端 runner 为
[`tools/run_w6_tuning.sh`](../tools/run_w6_tuning.sh)。
两次训练都完成了 30/30 与 60/60 epochs，分别约 20 分钟和 36 分 16 秒（RTX 4090）。
评估使用同一份 CPU 旋转 IoU 回退脚本。

## 限制

- 每个配置仅 1 个 seed；没有置信区间。
- 930 帧 mini-train，不是全量 KITTI；不得与榜单或预训练 A_ref 直接比较。
- 本实验只改学习率/epoch；未改损失函数权重，因此不声称验证了多种损失配置。
