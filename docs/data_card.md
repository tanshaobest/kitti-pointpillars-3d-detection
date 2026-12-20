# KITTI 数据卡（W2）

## 来源与规模

- 数据集：KITTI 3D Object Detection（相机坐标 3D 标注，LiDAR 点云）
- 官方数据入口：<https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d>
- 使用的原始压缩包（均从 KITTI 官方 S3 下载到云端本地高速盘）：
  - `data_object_velodyne.zip`（27 GB）
  - `data_object_image_2.zip`（13 GB）
  - `data_object_calib.zip`
  - `data_object_label_2.zip`
- 解压后只保留 `training/`：`velodyne`、`image_2`、`calib`、`label_2` 各 **7481** 个文件。
- `testing/` 无公开 3D 标签，**不用于验证或调参**。

## 划分

- 官方列表来自 OpenPCDet 仓库 `data/kitti/ImageSets/`：
  - `train.txt`：3712 帧
  - `val.txt`：3769 帧
  - 两者无重叠
- **mini-train**：从官方 `train.txt` 中，用 `random.Random(42).sample(..., 930)` 抽取 930 帧；
  输出到 `ImageSets/mini_train.txt`，并按 ID 排序保存，生成脚本为
  [`tools/make_kitti_mini_split.py`](../tools/make_kitti_mini_split.py)。
- **验证集**：保持官方 `val.txt` 的 3769 帧不变。`A_ref` 与后续 A/B 实验都在同一验证集上比较。
- 上述划分与 infos 已用于 A_ref、A10、A30 以及 W5–W7 的实验；最终配置与完整结果见 [`reports/M2.md`](../reports/M2.md)。

## 预处理与已知取舍

- OpenPCDet 0.6.0 生成的 `kitti_infos_train.pkl` 只含 930 帧 mini-train；
  `kitti_infos_val.pkl` 含 3769 帧官方 val；另有 `kitti_dbinfos_train.pkl` 与 `gt_database/`。
- `gt_database` 的实例数：Car 3325、Pedestrian 585、Cyclist 194、Van 277、Truck 112、Misc 78、Person_sitting 18、Tram 40。
- KITTI 的可选 `planes/` 道路平面数据没有下载。为不依赖它，训练配置
  [`configs/pointpillar_mini.yaml`](../configs/pointpillar_mini.yaml) 中 `USE_ROAD_PLANE: False`；
  其他 PointPillars 结构与默认配置一致。
- 数据只存在于云端实例的 `/home/featurize/data/kitti`（实例释放后可能删除）；
  仓库只保存划分、配置、工具和实验结果，不提交点云、图片、权重和 `.pkl`。

## 存储与复现

云端环境记录见 [`docs/cloud_setup.md`](cloud_setup.md)。在已安装 OpenPCDet 的云端环境中：

```bash
python tools/make_kitti_mini_split.py --kitti-root /home/featurize/data/kitti --num-train 930 --seed 42
python tools/create_kitti_mini_infos.py --openpcdet-root /home/featurize/work/OpenPCDet --kitti-root /home/featurize/data/kitti
```

`create_kitti_mini_infos.py` 复用了 OpenPCDet 的 `KittiDataset.get_infos` 和
`create_groundtruth_database`；因为上游在命令行入口中才导入 `Path`，脚本在调用前
把 `Path` 注入模块命名空间，并支持 `--gt-only` 仅重跑 gt_database。
