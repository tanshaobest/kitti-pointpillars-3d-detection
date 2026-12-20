# M2 草稿：PointPillars mini-train 受控实验与最终配置 B

状态：草稿（W7 完成）；W8 还需补推理延迟、部署/可视化验证、问答与最终校对。

## 一句话

在 930 帧 KITTI mini-train 上，从随机初始化训练 PointPillars；
用同一套官方 val 3769 帧 / AP_R40 评估栈做了数据增强单因素消融和学习率/训练预算实验，
经第二 seed 复核选定全增强、LR 0.003、60 epochs 的配置 B。

## 当前主结果（3D AP_R40 Moderate，KITTI val，IoU=0.70）

| 运行 | 训练/初始化 | Car | Pedestrian | Cyclist |
|---|---|---:|---:|---:|
| A_ref | 官方 PointPillars 预训练，只评估 | 78.42 | 51.45 | 62.94 |
| A10 | 930 帧 × 10 epochs，随机初始化 | 61.09 | 31.83 | 41.85 |
| A30 | 930 帧 × 30 epochs，随机初始化 | 69.88 | 38.43 | 55.06 |
| **B = e60** | 930 帧 × 60 epochs，随机初始化；seed 666/2027 | **70.89** | **40.19** | **53.85** |

B 的 Car 两个 seed 为 70.42 / 71.35，均值 70.89；三类均值 54.98。

## 实验链

1. **W5 数据增强单因素消融（seed 666）**：
   - 去掉 gt_sampling 后 Cyclist 55.06→3.24、Car 69.88→57.24；
   - 去掉 rotation：Car −3.11、Cyclist −12.45；
   - 去掉 flip：Cyclist −8.54；
   - 去掉 scaling：三类均值 −2.53，影响最小；
   - 只留 gt_sampling、去掉全部几何增强：三类均值 −31.07。
   所有单因素配置都未超过全增强 A30 的均值 54.46。
2. **W6 学习率与训练预算（seed 666）**：
   - LR 0.003→0.001：三类均值 54.46→52.01，全面下降；
   - LR 0.003、30→60 epochs：Car 69.88→70.42（+0.54），Pedestrian +2.06，
     Cyclist −3.58，三类均值 54.46→54.13，单 seed 下属于混合信号。
3. **W7 第二 seed 复核并按预注册规则选 B**：
   - seed 2027：A30 Car 69.52；e60 Car 71.35；
   - 两 seed 均值 e60 Car 70.89 vs A30 69.70（+1.19），三类均值 54.98 vs 53.33（+1.65）；
   - 依“Car 均值至少 +0.50 且三类均值不下降”的规则，B = e60。

## 可复现与评估口径

- 数据：KITTI 官方 train/val；mini-train=930 帧（seed 42 抽样），val=3769 帧；
  `mini_train` 与 val 不重叠；不使用 KITTI test 标签。
- 环境：Featurize RTX 4090 24GB，PyTorch 2.2.2+cu121，CUDA 12.1，
  spconv 2.3.8，OpenPCDet 0.6.0+233f849。
- 训练：PointPillars，batch size 4，Adam onecycle，LR 0.003，`--fix_random_seed`；
  `USE_ROAD_PLANE: False`；数据集、增广见 `configs/pointpillar_mini.yaml`。
- 评估：官方 KITTI Python evaluator 的 numba CUDA 旋转 IoU 在当前环境段错误；
  预测保存后改用 CPU BEV 旋转 IoU 回退，A_ref/A10/A30/W5/W6/W7 全部用同一回退口径。
- 指标：AP_R40，不是 Model Zoo 常用的 R11；不直接与 README 榜单数比较。
- 文件：`configs/pointpillar_mini.yaml`、`configs/ablations/`、`configs/tuning/`、
  `configs/B_final.yaml`、`tools/eval_kitti_from_result.py`、各 `reports/*.md`。

## 限制与失败分析

- 单数据集子集、两 seed；不能宣称泛化到全量 KITTI 或 SOTA。
- 自动驾驶类别不平衡明显：无 gt_sampling 时 Cyclist 几乎失效；
  即使 B，Cyclist 的两 seed 波动也较大（51.48 / 56.22）。
- 评估器的 numba CUDA 兼容问题已用 CPU 回退绕开；这不等同于修复原生 evaluator。
- B 与 A_ref 的差距说明：从 930 帧随机初始化训练 60 epochs 仍显著弱于官方预训练；
  这份工作只做真实、可复现的内部对照，没有蹭预训练权重或 test 标签。

## W8 待补

- 模型/推理的延迟或部署验证（先确认可用工具与运行路径）；
- 代表性可视化与最终 README/图表核对；
- 12 道项目问答、模拟面试、repo tag v1.0；
- 完成后再更新本文件为 M2 终稿并链接每个真实验证。
