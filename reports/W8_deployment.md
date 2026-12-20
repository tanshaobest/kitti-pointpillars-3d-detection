# W8：B 的推理验证、延迟与部署边界

日期：2026-12-20

## 验证对象

- 模型：最终配置 B（e60，全增强，LR 0.003，60 epochs，随机初始化）
- 主测对象：seed 666 checkpoint `epoch_60.pth` 的官方 val 预测；
  seed 2027 的同类推理也用于计时对照
- 数据：KITTI 官方 val，3769 帧
- 设备：Featurize 单卡 RTX 4090 24GB，OpenPCDet 0.6.0+233f849

## 1. 重新加载 checkpoint 并完整推理

自动评估阶段从磁盘重新加载 `checkpoint_epoch_60.pth`（日志 `Done loaded 127/127`），
对 3769 帧产出 `result.pkl`；随后官方 KITTI Python evaluator 的 numba CUDA 旋转 IoU
段错误，用同一套 `tools/eval_kitti_from_result.py` CPU 回退恢复指标。
seed 666 与 seed 2027 都完成了这条路径。

对 seed 666 的 91,433 个保存后预测做完整性统计（脚本见
[`tools/summarize_B_predictions.py`](../tools/summarize_B_predictions.py)）：

| 项目 | 值 |
|---|---:|
| val 帧数 | 3769 |
| 帧 ID 与 val info 顺序一致 | true |
| 含 NaN/Inf 的帧 | 0 |
| NMS 后预测总数 | 91,433 |
| 平均预测数/帧 | 24.259 |
| score ≥ 0.3 的预测数 | 27,705 |
| 无 score ≥ 0.3 预测的帧数 | 20 |
| Car Pred / GT（score≥0.3 口径） | 18,268 / 14,385 |
| Pedestrian Pred / GT（score≥0.3 口径） | 6,787 / 2,280 |
| Cyclist Pred / GT（score≥0.3 口径） | 2,650 / 893 |

注意：预测数量不是 AP，也没有按位置匹配真值，不能把数量比当作精度/召回率。
只能说它提示 Pedestrian/Cyclist 低分误报较多：分数阈值 0.3 下预测数约为 GT 数的 3 倍；
三类预测平均 score 为 Car 0.4229、Pedestrian 0.2191、Cyclist 0.2139。
原始汇总见 [`reports/B_prediction_summary.json`](B_prediction_summary.json)。

## 2. 端到端延迟

从训练日志中 `End training` 到 `Performance of EPOCH 60` 的时间差（含评估 dataloader
构建、数据加载/预处理、模型前向与后处理/NMS；batch size 4，943 个 batch，RTX 4090）：

| seed | 端到端时间（3769 帧） | 吞吐 | 平均每帧 |
|---|---:|---:|---:|
| 666 | 97.747 s | 38.56 FPS | 25.93 ms |
| 2027 | 127.467 s | 29.57 FPS | 33.82 ms |
| **两 seed 平均** | **112.607 s** | **33.47 FPS** | **29.88 ms** |

这是单次、包含数据管线的端到端计时，不是纯 GPU forward 的微基准；
原始日志在云端 `output/kitti_models/tuning/tune_lr003_e60/W6/train_*.log`
和 `.../W7_seed2027/train_*.log`。

## 3. 部署边界（不要夸大）

- 已验证：checkpoint 重载 → val 全量端到端推理 → result.pkl → CPU 回退评估 → 指标 JSON。
- **没有做**：ONNX/TensorRT 导出、量化/剪枝、CPU 推理、边缘设备部署、多并发压测、
  独立的 CUDA 同步逐层 microbenchmark、长跑稳定性测试。
- 因此这份验证证明的是“可复现的研究级推理管线”，不是生产部署或车载实时性认证。
  如被面试官追问延迟，应主动说明口径为 batch 4、含数据管线的端到端耗时。
