# A_ref：官方 PointPillars 预训练基线（W2）

## 设置

- 权重：OpenPCDet 官方 PointPillars `pointpillar_7728.pth`（model-18M，19,383,576 字节）
- 权重获取：OpenPCDet README 指向 Google Drive；当前云环境 SSL 连接失败，
  改从 GitHub 镜像 `gakkiri/simple-pointpillar/openpcdet-office-ckpt/pointpillar_7728.pth` 获取。
  该文件的 git blob SHA1 与 GitHub API 返回值一致：
  `1ffb848688ed2bbfcfc0a52cf9eec66506b419f8`。
- 验证集：官方 `val.txt` 的 3769 帧，未参与 mini-train 抽样；仅评估，不训练。
- 推理：`python test.py --cfg_file cfgs/kitti_models/pointpillar.yaml --batch_size 8 --workers 4 --ckpt ../checkpoints/pointpillar_7728.pth --extra_tag A_ref --eval_tag A_ref`
- 推理速度：472/472 batches，约 83 秒（RTX 4090 24GB）；平均每帧预测 16.965 个目标。

## 实测结果（AP_R40，百分比）

| 类别 | 3D AP Easy | 3D AP Moderate | 3D AP Hard | BEV AP Easy | BEV AP Moderate | BEV AP Hard |
|---|---:|---:|---:|---:|---:|---:|
| Car | 87.79 | **78.42** | 75.20 | 92.06 | 88.08 | 86.68 |
| Pedestrian | 57.30 | 51.45 | 46.87 | 61.73 | 56.12 | 52.19 |
| Cyclist | 81.57 | 62.94 | 58.96 | 85.26 | 66.34 | 62.35 |

主指标：**Car 3D AP_R40 Moderate = 78.42**（IoU=0.70，KITTI val 3769 帧）。
机器可读版本见 [`reports/A_ref_metrics_r40.json`](A_ref_metrics_r40.json)。

OpenPCDet 的 README Model Zoo 给出 PointPillar 的 R11 口径 moderate 参考值
Car 77.28 / Pedestrian 52.29 / Cyclist 62.68；这里记录的是 AP_R40，口径不同，
不直接与 README 数值相减比较。A_ref 只作为我们后续在 mini-train 上训练的对照。

## 评估器异常与处理（必须如实记录）

- 推理完成后，OpenPCDet 的官方 KITTI Python evaluator 在计算旋转 IoU 时
  触发 `segmentation fault`。最小复现：调用其 `numba.cuda` 的
  `rotate_iou_gpu_eval` 即崩溃（已确认不是数据缺失）。
- 预测已先保存为 `result.pkl`（3769 条，约 10.4 MB）；没有重新推理。
- 用 OpenPCDet 已编译的 C++ CPU `boxes_bev_iou_cpu` 替换旋转 IoU 入口，
  并复制上游 `eval.py`（只去掉 `numba.cuda` 导入后加载）完成官方 AP 计算。
  脚本：[`tools/eval_kitti_from_result.py`](../tools/eval_kitti_from_result.py)。
- 自测：随机 30×25 对旋转框与 OpenCV 凸多边形求交对比，最大绝对面积误差
  0.00732（浮点精度量级）；自测通过。
- 这是**CPU 旋转 IoU 回退**得到的官方 AP。后续训练/测试需要在同一评估栈下比较。
  如果后续修复 numba CUDA，应重跑 A_ref 并记录差异。

## 复现命令

```bash
cd /home/featurize/work/kitti-pointpillars-3d-detection
python -u tools/eval_kitti_from_result.py --self-test
python -u tools/eval_kitti_from_result.py
```

输出写入本目录的 `A_ref_metrics.txt` 和 `A_ref_metrics.json`。
云上原始预测位于：
`/home/featurize/work/OpenPCDet/output/kitti_models/pointpillar/A_ref/eval/epoch_7728/val/A_ref/result.pkl`。
