# M1：PointPillars KITTI mini-train 基线验收

日期：2026-12-20  
里程碑：W4 / M1（A30 可复现 baseline）

## 结论

在固定 930 帧 mini-train（从 KITTI 官方 train 划分按 seed=42 抽取）上，
从随机初始化训练 PointPillars 30 epochs，完成官方 val 3769 帧评估。
主指标 **Car 3D AP_R40 Moderate = 69.88**；训练、保存 checkpoint、
保存预测、评估、指标落盘和 GitHub 记录均为本次真实运行结果。

![A_ref / A10 / A30 3D AP_R40 对比](../figures/baseline_3d_ap_r40.png)

## 可复现资产

| 资产 | 位置 / 说明 |
|---|---|
| 数据划分 | `ImageSets/mini_train.txt`（930 条）、官方 `val.txt`（3769 条）；生成脚本 `tools/make_kitti_mini_split.py` |
| 数据卡 | [`docs/data_card.md`](../docs/data_card.md) |
| 训练配置 | [`configs/pointpillar_mini.yaml`](../configs/pointpillar_mini.yaml) |
| 云端环境 | [`docs/cloud_setup.md`](../docs/cloud_setup.md)：RTX 4090 24GB、PyTorch 2.2.2+cu121、CUDA 12.1、spconv 2.3.8、OpenPCDet 0.6.0 |
| A_ref 报告 | [`reports/A_ref.md`](A_ref.md) |
| A30 报告 | [`reports/A30.md`](A30.md) |
| 机器可读指标 | `reports/A30_metrics_r40.json` |
| 复现图表 | [`tools/plot_baseline_comparison.py`](../tools/plot_baseline_comparison.py) |

## M1 对照表（3D AP_R40 Moderate，KITTI val，IoU=0.70）

| 运行 | 初始化 | 训练 | Car | Pedestrian | Cyclist |
|---|---|---|---:|---:|---:|
| A_ref | 官方 PointPillars 预训练 | 只评估 | 78.42 | 51.45 | 62.94 |
| A10 | 随机 | 930 帧，10 epochs | 61.09 | 31.83 | 41.85 |
| **A30** | 随机 | 930 帧，30 epochs | **69.88** | **38.43** | **55.06** |

完整 Easy / Moderate / Hard、BEV 数值见 [`reports/A30.md`](A30.md)。

## 复现命令

```bash
cd /home/featurize/work/OpenPCDet/tools
python train.py --cfg_file cfgs/kitti_models/pointpillar_mini.yaml \
  --batch_size 4 --epochs 30 --workers 4 --extra_tag A30 \
  --ckpt_save_interval 10 --fix_random_seed

cd /home/featurize/work/kitti-pointpillars-3d-detection
python -u tools/eval_kitti_from_result.py --tag A30 --result \
  /home/featurize/work/OpenPCDet/output/kitti_models/pointpillar_mini/A30/eval/eval_with_train/epoch_30/val/result.pkl
```

训练使用 `--fix_random_seed`（OpenPCDet 内部 seed 666），关闭了 KITTI 可选的
道路平面增强（`USE_ROAD_PLANE: False`），其他增广与结构沿用 PointPillars 默认配置。

## 评估口径与限制（必须保留）

- 我们报告 **AP_R40**。OpenPCDet README 的 Model Zoo 数字是 **R11** 口径，
  不能与这里的数字直接比较。A_ref 是同一套评估栈下的对照。
- A_ref、A10、A30 的验证集都是官方 val 3769 帧；mini-train 没有与其重叠。
- 官方 KITTI Python evaluator 的 `numba.cuda` 旋转 IoU 在当前环境段错误。
  我们在预测保存后用已编译的 CPU BEV IoU 算子替换旋转 IoU 入口；
  随机旋转框自测的最大绝对面积误差 0.00732（float32 量级）。
  这是 CPU 回退评估结果；后续若修复 CUDA evaluator，应重跑并记录差异。
- A30 只训练了 1 个 seed，没有在全量 KITTI train 上训练，
  也没有使用官方 test 标签；它只是本项目内部的受控 baseline，不是榜单成绩。
- A30 仍低于预训练 A_ref；不能把 A30 写成“超过预训练”或“达到 SOTA”。

## 下一步（W5）

固定数据划分、seed、训练 epoch 与评估口径，开始数据增强消融：
1. 以 A30 配置为 baseline；
2. 分别关闭 / 保留 `gt_sampling`、random flip、global rotation、global scaling；
3. 每次只改一个因素，记录 Car 3D AP_R40 Moderate 与 BEV AP，并保存配置、日志、指标。
