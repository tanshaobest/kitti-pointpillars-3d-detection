# KITTI PointPillars 3D Object Detection

基于 OpenPCDet / PointPillars 的个人项目。训练集是从 KITTI 官方 train 中按 seed 42 固定抽取的 930 帧 mini-train，模型随机初始化；评估使用官方 val 3769 帧，指标为 AP_R40、IoU 0.70。仓库保存训练配置、数据划分脚本、评估回退实现、可视化与实测报告。

主结果：最终配置 **B（e60）** 的 Car 3D AP_R40 Moderate 为 **70.89**（两个 seed：70.42 / 71.35）。

## 成果摘要

最终选定的 B 使用全增强、LR 0.003、60 epochs、batch size 4、随机初始化。两个 seed 的 Car / Pedestrian / Cyclist 3D AP_R40 Moderate 均值为 **70.89 / 40.19 / 53.85**。按同一 val 口径，30 epochs 的 A30 对应均值为 69.70 / 37.47 / 52.81，三类均值是 53.33；B 为 54.98。

数据增强消融里，gt_sampling 的影响最突出：去掉后 Cyclist 从 55.06 降到 3.24，Car 从 69.88 降到 57.24。学习率从 0.003 降到 0.001 没有收益；60 epochs 在 seed 666 上把 Car 提高了 0.54，但 Cyclist 下降 3.58，三类均值也略降，因此补做了第二 seed 复核。

B 的两个 checkpoint 都重新加载并完成了 3769 帧 val 推理。seed 666 的 91,433 个 NMS 后预测无 NaN/Inf；batch 4 的端到端平均耗时为 29.88 ms/帧（单卡 RTX 4090，含数据管线）。没有做 ONNX/TensorRT 导出。

## 实验设置

数据取 KITTI 3D detection 官方 train / val。mini-train 由 `random.Random(42).sample(..., 930)` 从官方 `train.txt` 抽取，val 保持 3769 帧不变；test 没有公开 3D 标签，本项目没有使用。划分细节见 [数据卡](docs/data_card.md)。

训练在 Featurize 单卡 RTX 4090 24GB 上完成，环境为 PyTorch 2.2.2+cu121、CUDA 12.1、spconv 2.3.8、OpenPCDet 0.6.0+233f849。配置以官方 `pointpillar.yaml` 为基础，设置 `USE_ROAD_PLANE: False`、batch size 4、Adam onecycle、LR 0.003；A10、A30、B 都是随机初始化，用 `--fix_random_seed` 固定 seed。各实验只改变数据增强、学习率、epochs 或 seed 中的一项。安装与排错记录见 [云端环境记录](docs/cloud_setup.md)。

除非特别说明，下文的数值均为 **KITTI val 3769 帧上的 3D AP_R40 Moderate**。AP_R40 与 OpenPCDet Model Zoo 常用的 R11 不同，不能直接横向比较；这里的 A_ref 是在同一 R40 评估栈上重算的值。3D / BEV 的 Easy、Moderate、Hard 完整表见各实验报告。

### 评估器问题与统一口径

官方 KITTI Python evaluator 的 numba CUDA 旋转 IoU 在本环境会段错误。训练与推理本身正常，`result.pkl` 也会在崩溃前保存。为继续评估，`tools/eval_kitti_from_result.py` 改为调用 OpenPCDet 的 CPU BEV IoU 实现（`boxes_bev_iou_cpu`）计算旋转框 IoU，其余判断和统计仍沿用 evaluator 的 criterion 接口。

回退实现先用随机旋转框与 OpenCV `intersectConvexConvex` 对比，最大绝对面积误差为 0.00732。这只验证了旋转框面积计算的一致性，不代表它与官方 CUDA 实现完全等价。A_ref、A10、A30、W5、W6、W7 和 B 的所有数字都使用同一套回退，报告中也保留了这个限制。

## 基线：A_ref、A10 与 A30

| 运行 | 训练数据 | 初始化 | Car | Pedestrian | Cyclist |
|---|---|---|---:|---:|---:|
| A_ref | 未在 mini-train 上训练 | 官方 PointPillars 预训练权重 | 78.42 | 51.45 | 62.94 |
| A10 | 930 帧 × 10 epochs | 随机初始化 | 61.09 | 31.83 | 41.85 |
| **A30** | 930 帧 × 30 epochs | 随机初始化 | **69.88** | **38.43** | **55.06** |

A_ref 是官方预训练权重在同一套 R40 评估下的参考值，它的训练数据远多于这里的 930 帧，不能把它与 A10、A30 的差值当作方法差异。A10 主要用来确认训练、保存和评估流程；A30 是后续消融的 baseline。

![A_ref / A10 / A30 3D AP_R40 对比](figures/baseline_3d_ap_r40.png)

完整结果与对比说明见 [A_ref 报告](reports/A_ref.md)、[A10 报告](reports/A10.md)、[A30 报告](reports/A30.md) 和 [M1 baseline](reports/M1_baseline.md)。

## W5：数据增强消融

固定 seed 666、30 epochs，只改 `DATA_AUGMENTOR.AUG_CONFIG_LIST`。下表的 `abl_no_geometric` 同时去掉 flip、rotation 和 scaling，只保留 gt_sampling；其余消融行每次只去掉一项。

| 运行 | 移除的增强 | Car | Pedestrian | Cyclist |
|---|---|---:|---:|---:|
| **A30** | 无 | **69.88** | **38.43** | **55.06** |
| `abl_no_gt_sampling` | gt_sampling | 57.24 | 27.99 | 3.24 |
| `abl_no_flip` | random_world_flip | 67.90 | 34.70 | 46.52 |
| `abl_no_rotation` | random_world_rotation | 66.77 | 38.35 | 42.61 |
| `abl_no_scaling` | random_world_scaling | 68.84 | 38.59 | 48.34 |
| `abl_no_geometric` | flip + rotation + scaling | 50.39 | 8.33 | 11.44 |

gt_sampling 决定小类的可见样本数量。去掉它后，平均预测对象数也从 27.427 降到 10.467，Cyclist 的 AP 几乎归零。去掉旋转时 Car 和 Cyclist 都下降，去掉缩放的影响最小（三类均值下降 2.53，其中 Pedestrian 的 +0.16 更像单 seed 波动）。把三种几何增强全部去掉后，三类均值下降 31.07。

这些结果来自一个 seed，应视为消融线索，不能据此判断总体显著性。完整 3D/BEV 表见 [W5 报告](reports/W5_ablation.md)，原始数字见 [W5 metrics](reports/W5_ablation_metrics.json)。

![W5 数据增强消融](figures/w5_ablation_3d_ap_r40.png)

## W6：学习率与训练预算

| 运行 | 学习率 | epochs | Car | Pedestrian | Cyclist | 三类均值 |
|---|---:|---:|---:|---:|---:|---:|
| A30 | 0.003 | 30 | 69.88 | 38.43 | 55.06 | 54.46 |
| `tune_lr001_e30` | 0.001 | 30 | 69.30 | 33.76 | 52.96 | 52.01 |
| `tune_lr003_e60` | 0.003 | 60 | **70.42** | 40.49 | 51.48 | 54.13 |

表中三类均值是 Car、Pedestrian、Cyclist 三个 Moderate AP 的算术平均，只作为辅助比较，不是官方综合指标。把学习率降到 0.001 后三类均值下降 2.45；训练到 60 epochs 时 Car 提高 0.54，但 Cyclist 下降 3.58，三类均值也低于 A30 的 54.46。这个结果不足以判断 60 epochs 更好，所以进入了 W7 的第二 seed 复核。

完整结果见 [W6 报告](reports/W6_tuning.md) 与 [W6 metrics](reports/W6_tuning_metrics.json)。

![W6 学习率与训练预算对比](figures/w6_tuning_3d_ap_r40.png)

## W7：第二 seed 复核与最终配置 B

W7 在训练前先把选择规则写进 [选择规则](reports/W7_b_protocol.md)：60 epochs 的 Car 两 seed 均值至少比 A30 高 0.50，且三类均值不能下降，才采用 60 epochs。

| 候选 | seed 666 Car / Ped / Cyc | seed 2027 Car / Ped / Cyc | 两 seed 均值（3D Moderate） |
|---|---|---|---:|
| A30（30 epochs） | 69.88 / 38.43 / 55.06 | 69.52 / 36.51 / 50.56 | 69.70 / 37.47 / 52.81 |
| **B = e60（60 epochs）** | 70.42 / 40.49 / 51.48 | 71.35 / 39.88 / 56.22 | **70.89 / 40.19 / 53.85** |

实际结果是 Car 两 seed 均值高 1.19（≥0.50），三类均值高 1.65，规则满足，因此选定 **B = e60：全增强、LR 0.003、60 epochs、batch size 4、随机初始化**，配置见 [`configs/B_final.yaml`](configs/B_final.yaml)。两个 seed 的 Car 都高于各自的 A30（+0.54、+1.83）。

这里只有两个 seed，没有做显著性检验；Cyclist 的两次结果相差 4.74，不能忽略。完整数值见 [W7 验证](reports/W7_B_validation.md) 与 [W7 metrics](reports/W7_B_metrics.json)。

![W7 两个候选的双 seed 对比](figures/w7_b_seed_comparison.png)

## 推理验证与定性案例

B 的两个 seed 都从磁盘重新加载了 `checkpoint_epoch_60.pth`，对 val 3769 帧完成端到端推理（batch 4，943 个 batch）。从训练日志的 end training 到 Epoch 60 性能输出计时：

| seed | 3769 帧耗时 | 吞吐 | 平均每帧 |
|---|---:|---:|---:|
| 666 | 97.747 s | 38.56 FPS | 25.93 ms |
| 2027 | 127.467 s | 29.57 FPS | 33.82 ms |
| **平均** | **112.607 s** | **33.47 FPS** | **29.88 ms** |

计时包含评估 dataloader 初始化、数据读取与预处理、模型前向、后处理和 NMS，是单次端到端计时，不是纯 forward 的微基准。项目没有做 ONNX/TensorRT、量化、CPU 或边缘设备部署，也没有生产环境的并发压测。

seed 666 共输出 91,433 个 NMS 后预测，平均每帧 24.259 个；帧数与 val info 一致，顺序一致，无 NaN/Inf。score ≥ 0.3 的预测有 27,705 个，20 帧没有达到该阈值的预测。按类别看，score ≥ 0.3 的预测数 / GT 数是 Car 18,268 / 14,385、Pedestrian 6,787 / 2,280、Cyclist 2,650 / 893；三类平均 score 分别为 0.4229、0.2191、0.2139。这些是预测计数，不是匹配后的真阳性或 AP；它只说明小类的低置信度误报仍然偏多。完整统计见 [B 预测统计](reports/B_prediction_summary.json) 和 [W8 部署报告](reports/W8_deployment.md)。

下面两幅图来自 seed 666 的结果。点云按高度着色，虚线是 GT，实线是预测；为便于阅读，只画每类按 score 排序的前 5 个预测框，不是 AP 的匹配可视化。

**000035，典型帧。** GT 有 Car×3、Cyclist×1、Pedestrian×1；NMS 后共 54 个预测，score ≥ 0.3 的为 Car×5、Cyclist×1、Pedestrian×1。

![W8 典型帧 000035：B 的 BEV 检测 overlay](figures/w8_case_000035.jpg)

**000001，Cyclist 漏检。** GT 有 Truck×1、Car×1、Cyclist×1；NMS 后 17 个预测，Cyclist 没有 score ≥ 0.3 的预测，图中显示的 Cyclist 框分数都低于 0.3。

![W8 漏检案例 000001：B 的 BEV 检测 overlay](figures/w8_case_000001.jpg)

## 复现

环境、依赖编号和排错过程见 [云端环境记录](docs/cloud_setup.md)；四个 KITTI 压缩包、mini-train 的生成方式见 [数据卡](docs/data_card.md)。数据、权重和训练输出没有提交到仓库。

以下命令以 Featurize 的默认路径为例，环境与数据已准备好后执行：

```bash
cd /home/featurize/work/kitti-pointpillars-3d-detection

# 930 帧 mini-train、val infos 和 gt_database
python tools/make_kitti_mini_split.py \
  --kitti-root /home/featurize/data/kitti --num-train 930 --seed 42
python tools/create_kitti_mini_infos.py \
  --openpcdet-root /home/featurize/work/OpenPCDet \
  --kitti-root /home/featurize/data/kitti

# 训练 B（seed 666）
OP=/home/featurize/work/OpenPCDet
cp configs/B_final.yaml "$OP/tools/cfgs/kitti_models/B_final.yaml"
cd "$OP/tools"
python train.py --cfg_file cfgs/kitti_models/B_final.yaml \
  --batch_size 4 --epochs 60 --workers 4 \
  --extra_tag B_repro --ckpt_save_interval 60 --fix_random_seed

# 自动评估若在 numba CUDA IoU 处崩溃，result.pkl 已保存，改用 CPU 回退
cd /home/featurize/work/kitti-pointpillars-3d-detection
python -u tools/eval_kitti_from_result.py --tag B_repro \
  --result "$OP/output/kitti_models/B_final/B_repro/eval/eval_with_train/epoch_60/val/result.pkl"
```

上述命令用 seed 666 复现单 seed 的 70.42；受浮点实现影响，重现结果不一定每一位小数一致。要复核两 seed 均值 70.89 及 W5、W6 的全部对照，可使用 `tools/run_w7_b_seeds.sh`、`tools/run_w5_ablations.sh`、`tools/run_w6_tuning.sh`，脚本默认同样使用 `/home/featurize/work` 下的路径。

![KITTI 000008 BEV height](figures/bev_000008_height.png)

早期数据检查用 `python tools/plot_bev.py` 为 000008 帧生成高度、强度、距离三张图；[强度视图](figures/bev_000008_intensity.png)与[距离视图](figures/bev_000008_range.png)可直接查看。

## 已知限制

- 训练集只有 930 帧 mini-train，报告中的结果不能等同于全量 KITTI train 或 KITTI test leaderboard。
- 只有两个 seed；W5、W6 各只有 seed 666 一个 seed，没有显著性检验，Cyclist 的波动尤其明显。
- 只使用单帧 LiDAR 输入和 PointPillars 一个模型家族，没有相机融合、时序融合或新的检测头设计。
- 所有指标使用 CPU 旋转 IoU 回退；自测只覆盖面积计算，未在 KITTI 官方服务器上提交 test。
- 未做 ONNX/TensorRT 导出与生产部署；延迟是一次训练日志的端到端计时，不是严格推理基准。

## 项目总结

这个项目完成了一条从数据划分、训练、评估到推理检查的闭环，最终落在 930 帧 mini-train 上的受控实验。B 的 Car 3D AP_R40 Moderate 为 70.89（两 seed 均值），比 A30 的两 seed 均值高 1.19。消融结果表明，在这个小训练集上，gt_sampling 对 Cyclist 的影响最大；继续训练到 60 epochs 或降低学习率，收益并不稳定。

比单一分数更重要的，是数字的适用范围：数据划分固定，所有模型共用同一套评估口径，B 的选择规则在复核前写好，失败案例和评估器回退的限制也都留在仓库里。因此 70.89 只能说明这套 mini-train、这两个 seed 和这个评估栈下的结果，不能外推到全量 KITTI，更不能用来说明模型已经可以部署。

如果继续做，我会先补更多 seed 和全量 train 的对照，再考虑时序融合或 ONNX/TensorRT 导出。就当前阶段，项目的代码、配置、报告和复现步骤已经齐全，主要工作到此收尾。
