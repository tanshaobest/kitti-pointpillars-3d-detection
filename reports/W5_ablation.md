# W5：数据增强单因素受控消融（单 seed）

日期：2026-12-20

## 问题与设计

在固定 A30 基线上，一次只移除一项数据增强，观察 KITTI 官方 val 3769 帧上的变化。
除 `DATA_CONFIG.DATA_AUGMENTOR.AUG_CONFIG_LIST` 外，数据划分、模型、随机种子
（`--fix_random_seed`，内部 seed 666）、batch size 4、30 epochs、学习率计划与
评估口径保持相同。

- 基线：A30，包含 `gt_sampling`、随机翻转、随机旋转、随机缩放
- 消融：分别移除上述四项中的一项；最后一项只保留 `gt_sampling`（移除全部几何增强）
- 初始化为随机初始化；每个配置只跑 1 个 seed
- 指标：KITTI val 3769 帧，AP_R40，IoU=0.70；配置见
  [`configs/ablations/`](../configs/ablations)，运行器见
  [`tools/run_w5_ablations.sh`](../tools/run_w5_ablations.sh)

## 主结果：3D AP_R40 Moderate（%）

| 运行 | 移除的增强 | Car | Pedestrian | Cyclist | 三类均值 | 均值 Δ |
|---|---|---:|---:|---:|---:|---:|
| **A30** | 无（全部保留） | **69.88** | **38.43** | **55.06** | **54.46** | — |
| `abl_no_gt_sampling` | gt_sampling | 57.24 | 27.99 | 3.24 | 29.49 | −24.97 |
| `abl_no_flip` | random_world_flip | 67.90 | 34.70 | 46.52 | 49.71 | −4.75 |
| `abl_no_rotation` | random_world_rotation | 66.77 | 38.35 | 42.61 | 49.24 | −5.21 |
| `abl_no_scaling` | random_world_scaling | 68.84 | 38.59 | 48.34 | 51.92 | −2.53 |
| `abl_no_geometric` | flip + rotation + scaling | 50.39 | 8.33 | 11.44 | 23.39 | −31.07 |

“三类均值”和 Δ 是 Car/Pedestrian/Cyclist 三项 Moderate 的算术平均，仅用于汇总，不是 KITTI 官方指标。
完整 3D/BEV Easy/Moderate/Hard 数值见
[`reports/W5_ablation_metrics.json`](W5_ablation_metrics.json)。

![W5 数据增强消融，3D AP_R40 Moderate](../figures/w5_ablation_3d_ap_r40.png)

## 观察

1. **gt_sampling 的影响最大且集中在 Cyclist**：去掉后 Cyclist 3D Moderate
   从 55.06 降到 3.24，Car 从 69.88 降到 57.24；每帧平均预测目标数也从
   27.427 降到 10.467。该配置下 Cyclist 几乎失效，不能解释为“小幅波动”。
2. **旋转增强对 Cyclist 和 Car 都重要**：去掉 random_world_rotation 后
   Cyclist −12.45、Car −3.11；Pedestrian 基本不变（−0.08）。
3. **翻转增强主要影响 Cyclist 和 Pedestrian**：去掉 random_world_flip 后
   Cyclist −8.54、Pedestrian −3.73、Car −1.98。
4. **缩放是四项中影响最小的一项**：去掉后三类均值 −2.53，Car −1.04、
   Cyclist −6.72、Pedestrian +0.16。Pedestrian 的小幅升高在单 seed 下
   不能当作收益，只能视为接近噪声。
5. **保留 gt_sampling 但移除全部几何增强仍会崩溃**：`abl_no_geometric`
   的 Car/Pedestrian/Cyclist 分别为 50.39/8.33/11.44，三类均值 −31.07；
   平均预测对象数降到 17.692。几何增强不能省略。
6. 在本次单 seed 结果里，完整 A30 增强组合的三类均值为 54.46，是六组最高；
   去掉缩放最接近基线。后续 B 不能仅凭这组单 seed 结果宣称“最优”。

## 限制

- 只跑了 **1 个 seed**，没有方差/置信区间；小于约 1 AP 的差异不应过度解释。
- 只是 930 帧 mini-train、30 epochs 的内部受控比较，不是全量 KITTI 结论，
  也不能与预训练 A_ref 直接比较。
- 评估仍使用与 A_ref/A10/A30 相同的 CPU 旋转 IoU 回退；所有 run 口径一致。
- 本表是消融信号，不是最终 B；若做 B，应固定候选增强组合并跑重复 seed。

## 复现入口

云端仓库已保存每次的原始评估 JSON：`reports/abl_<variant>_metrics.json`。
本仓库保留汇总 JSON、五项配置、配置生成器和运行器。

```bash
# 生成配置（本机已生成，可重复）
python tools/make_ablation_configs.py

# 在 Featurize 实例上顺序运行五项训练 + CPU 回退评估
bash tools/run_w5_ablations.sh
```
