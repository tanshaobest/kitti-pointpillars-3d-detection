# KITTI PointPillars 3D Object Detection

个人项目：基于 OpenPCDet / PointPillars 跑通 KITTI 点云 3D 目标检测，并完成可复现的评估、可视化与受控消融。

## 目标

- 数据：KITTI 3D detection，官方 train/val 划分；固定 mini-train 子集，**不使用 test 标签**。
- 模型：PointPillars，唯一模型线，不换模型家族。
- 主指标：Car 3D AP（Moderate，IoU=0.7；当前记录 AP_R40）；同步报告 BEV AP。
- 里程碑：
  - [x] W1：环境、数据读取、BEV 可视化
  - [x] W2：OpenPCDet 云端环境、KITTI 数据准备、A_ref 预训练基线
  - [x] W3：930 帧 mini-train 上的 A10（10 epochs，随机初始化）
  - [x] W4：可复现 baseline A30 + M1 报告
  - [x] W5：数据增强单因素消融（单 seed）
  - [x] W6：学习率与训练预算受控实验（单 seed）
  - [x] W7：第二 seed 复核并选定最终配置 B
  - [x] W8：推理验证、可视化、问答、模拟面试、M2 终稿与 v1.0
- 原则：先跑通闭环，再补原理；数据/权重/输出不入库；所有指标以实测为准。

## 当前状态

- [x] Day 1：Git / SSH 配置完成
- [x] 初始仓库骨架
- [x] Python / NumPy / Matplotlib 环境检查
- [x] KITTI `.bin` 点云读取与 BEV 可视化（高度 / 强度 / 距离）
- [x] 本地 PyTorch 2.16.0+cpu（张量 / autograd 小练习通过）
- [x] W2 云端 GPU 环境：RTX 4090，PyTorch 2.2.2+cu121，CUDA 12.1 / nvcc 12.1.105，spconv 2.3.8；OpenPCDet 0.6.0 编译与 CUDA 算子导入通过，见 [云端环境记录](docs/cloud_setup.md)
- [x] KITTI 数据：官方 train/val，mini-train 930 帧（seed=42），官方 val 3769 帧；见 [数据卡](docs/data_card.md)
- [x] A_ref：官方 PointPillars 预训练权重在官方 val 上的实测结果；Car 3D AP_R40 Moderate = **78.42**，见 [A_ref 报告](reports/A_ref.md)
- [x] A10：930 帧 mini-train、随机初始化、10 epochs；Car 3D AP_R40 Moderate = **61.09**，见 [A10 报告](reports/A10.md)
- [x] A30：930 帧 mini-train、随机初始化、30 epochs；Car 3D AP_R40 Moderate = **69.88**，见 [A30 报告](reports/A30.md)
- [x] M1 baseline 验收报告：[`reports/M1_baseline.md`](reports/M1_baseline.md)（含 A_ref/A10/A30 对比图与复现步骤）
- [x] W5 数据增强消融：结果与限制见 [`reports/W5_ablation.md`](reports/W5_ablation.md)
- [x] W6 学习率/训练预算：Car 最高为 60 epochs 的 70.42，但三类均值未提升；见 [`reports/W6_tuning.md`](reports/W6_tuning.md)
- [x] W7 复核：B 选定为 60 epochs 全增强；两 seed Car 70.42 / 71.35，均值 **70.89**；见 [`reports/W7_B_validation.md`](reports/W7_B_validation.md)
- [x] W8 收尾：推理验证、BEV 定性案例、12 道问答、模拟面试与 [M2 终稿](reports/M2.md)；仓库 tag `v1.0`

## 环境检查

```bash
python tools/check_env.py
```

首次运行会显示 Python 版本以及 `numpy`、`matplotlib`、`torch` 等包的安装状态。本地已安装 Python 3.14、NumPy、pandas、Matplotlib 和 PyTorch 2.16.0+cpu；本地 PyTorch 只用于张量、autograd 和小模型练习，**OpenPCDet 训练走 W2 的云 Linux GPU 环境**。

本地基础依赖见 `requirements-local.txt`。

## A_ref 预训练基线

| 类别 | 3D AP_R40 Easy | 3D AP_R40 Moderate | 3D AP_R40 Hard |
|---|---:|---:|---:|
| Car | 87.79 | **78.42** | 75.20 |
| Pedestrian | 57.30 | 51.45 | 46.87 |
| Cyclist | 81.57 | 62.94 | 58.96 |

口径：官方 KITTI val 3769 帧、IoU=0.70、AP_R40；模型为官方 PointPillars 预训练权重（未在 mini-train 上训练）。完整 3D/BEV 表、评估器回退说明和复现命令见 [A_ref 报告](reports/A_ref.md)。

## A10 基线（10 epochs）

| 运行 | 训练数据 | 初始化 | Car 3D AP_R40 Moderate |
|---|---|---|---:|
| A_ref | 只评估 | 官方预训练 | 78.42 |
| **A10** | 930 帧 mini-train × 10 epochs | 随机初始化 | **61.09** |

A10 的 Pedestrian / Cyclist 3D AP_R40 Moderate 分别为 31.83 / 41.85。完整结果见 [A10 报告](reports/A10.md)。A10 只用于确认训练闭环，尚未达到最终 baseline；下一步是 A30（M1）。

## A30 baseline（30 epochs）

| 运行 | 训练数据 | 初始化 | Car | Pedestrian | Cyclist |
|---|---|---|---:|---:|---:|
| A_ref | 只评估 | 官方预训练 | 78.42 | 51.45 | 62.94 |
| A10 | 930 帧 × 10 epochs | 随机初始化 | 61.09 | 31.83 | 41.85 |
| **A30** | 930 帧 × 30 epochs | 随机初始化 | **69.88** | **38.43** | **55.06** |

表中数值为 3D AP_R40 Moderate（KITTI val 3769 帧，IoU=0.70）。完整 Easy/Moderate/Hard 和 BEV 表见 [A30 报告](reports/A30.md)。A30 相比 A10 有提升，但仍低于 A_ref；M1 baseline 验收报告和对比图已完成。

![A_ref / A10 / A30 3D AP_R40 对比](figures/baseline_3d_ap_r40.png)

**M1 baseline 验收报告已完成：**[`reports/M1_baseline.md`](reports/M1_baseline.md)。

## W5 数据增强消融（3D AP_R40 Moderate）

| 运行 | 移除的增强 | Car | Pedestrian | Cyclist |
|---|---|---:|---:|---:|
| **A30 baseline** | 全部保留 | **69.88** | **38.43** | **55.06** |
| `abl_no_gt_sampling` | gt_sampling | 57.24 | 27.99 | 3.24 |
| `abl_no_flip` | random_world_flip | 67.90 | 34.70 | 46.52 |
| `abl_no_rotation` | random_world_rotation | 66.77 | 38.35 | 42.61 |
| `abl_no_scaling` | random_world_scaling | 68.84 | 38.59 | 48.34 |
| `abl_no_geometric` | flip + rotation + scaling | 50.39 | 8.33 | 11.44 |

一次只移除一项增强，其余配置、seed、epoch 与评估口径固定。单 seed 结果只作消融信号，不当作最终结论。
完整 3D/BEV Easy/Moderate/Hard 与限制见 [`reports/W5_ablation.md`](reports/W5_ablation.md)。

![W5 数据增强消融](figures/w5_ablation_3d_ap_r40.png)

## W6 学习率与训练预算

| 运行 | 学习率 | epochs | Car | Pedestrian | Cyclist | 三类均值 |
|---|---:|---:|---:|---:|---:|---:|
| A30 | 0.003 | 30 | 69.88 | 38.43 | 55.06 | 54.46 |
| `tune_lr001_e30` | 0.001 | 30 | 69.30 | 33.76 | 52.96 | 52.01 |
| `tune_lr003_e60` | 0.003 | 60 | **70.42** | 40.49 | 51.48 | 54.13 |

数值为 3D AP_R40 Moderate，KITTI 官方 val 3769 帧。降低学习率全面变差；
60 epochs 的 Car 小幅提高但 Cyclist 下降、三类均值略降，单 seed 下不能直接宣称改进。
见 [W6 报告](reports/W6_tuning.md) 与 [指标 JSON](reports/W6_tuning_metrics.json)。

![W6 学习率与训练预算对比](figures/w6_tuning_3d_ap_r40.png)

## W7 最终 B：seed 2027 复核

| 候选 | seed 666 Car / Ped / Cyc | seed 2027 Car / Ped / Cyc | 两 seed 均值（3D Moderate） |
|---|---|---|---:|
| A30-30ep | 69.88 / 38.43 / 55.06 | 69.52 / 36.51 / 50.56 | 69.70 / 37.47 / 52.81 |
| **B = e60-60ep** | 70.42 / 40.49 / 51.48 | 71.35 / 39.88 / 56.22 | **70.89 / 40.19 / 53.85** |

按运行前登记的规则（Car 两 seed 均值至少高 0.50 且三类均值不降），选定
**B = e60：全增强、LR 0.003、60 epochs、batch size 4，随机初始化**；
对应 [`configs/B_final.yaml`](configs/B_final.yaml)。
主指标 **Car 3D AP_R40 Moderate = 70.89（两 seed 均值）**，三类均值 54.98。
完整数值与限制见 [`reports/W7_B_validation.md`](reports/W7_B_validation.md)，
项目终稿见 [`reports/M2.md`](reports/M2.md)。

![W7 两个候选的双 seed 对比](figures/w7_b_seed_comparison.png)

## W8 收尾：推理验证、案例与面试准备

- **推理验证：** B 的两个 seed 都重载 checkpoint 并对 3769 帧 val 推理，输出 94k 量级预测，
  帧顺序一致、无 NaN/Inf；端到端（batch 4，含数据管线）25.93 / 33.82 ms/帧，
  平均 29.88 ms/帧（33.47 FPS，单 RTX 4090）。未做 ONNX/TensorRT 或生产压测。
  见 [`reports/W8_deployment.md`](reports/W8_deployment.md)。
- **定性案例：** 000035（典型：GT Car×3、Cyclist×1、Pedestrian×1）与 000001
  （Cyclist 漏检：Cyclist 在 score≥0.3 下无预测）。

![W8 典型帧 000035：B 的 BEV 检测 overlay](figures/w8_case_000035.jpg)

![W8 漏检案例 000001：B 的 BEV 检测 overlay](figures/w8_case_000001.jpg)

- **面试准备：** [`docs/interview_qa.md`](docs/interview_qa.md)（12 道问答）与
  [`docs/mock_interview.md`](docs/mock_interview.md)（25–30 分钟模拟面试与评分表）。
- **M2 终稿：** [`reports/M2.md`](reports/M2.md)。

## BEV 可视化

```bash
python tools/plot_bev.py
```

运行后为 KITTI `000008` 帧生成高度、反射强度和距离三张 BEV 图：

![KITTI 000008 BEV height](figures/bev_000008_height.png)

[查看反射强度视图](figures/bev_000008_intensity.png) · [查看距离视图](figures/bev_000008_range.png)

## 后续命令

```bash
# 查看仓库状态
git status

# 查看提交记录
git log --oneline
```

## 目录约定

```text
tools/       环境检查、数据读取、可视化等小工具
configs/     训练与评估配置
docs/        数据卡、实验日志与分析
reports/     周报与里程碑报告
figures/     可视化结果
```

数据、权重和大文件不进入 Git；W2–W8 已完成并记录在 README，M2 终稿位于
[`reports/M2.md`](reports/M2.md)，版本 `v1.0`。
