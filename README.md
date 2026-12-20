# KITTI PointPillars 3D Object Detection

2027 届春招个人项目：基于 OpenPCDet / PointPillars 跑通 KITTI 点云 3D 目标检测，并完成可复现的评估、可视化与受控消融。

## 目标

- 数据：KITTI 3D detection，官方 train/val 划分；固定 mini-train 子集，**不使用 test 标签**。
- 模型：PointPillars，唯一模型线，不换模型家族。
- 主指标：Car 3D AP（Moderate，IoU=0.7）；同步报告 BEV AP。
- 里程碑：
  - [x] W1：环境、数据读取、BEV 可视化
- [ ] W4：可复现 baseline A30（M1）
- [ ] W8：最优配置 B、消融、失败分析（M2）
- 原则：先跑通闭环，再补原理；数据/权重/输出不入库；所有指标以实测为准。

## 当前状态

- [x] Day 1：Git / SSH 配置完成
- [x] 初始仓库骨架
- [x] Python / NumPy / Matplotlib 环境检查
- [x] KITTI `.bin` 点云读取与 BEV 可视化（高度 / 强度 / 距离）
- [x] 本地 PyTorch 2.16.0+cpu（张量 / autograd 小练习通过）
- [x] W2 云端 GPU 环境：RTX 4090，PyTorch 2.2.2+cu121，CUDA 12.1 / nvcc 12.1.105，spconv 2.3.8；OpenPCDet 0.6.0 编译与 CUDA 算子导入通过，见 [云端环境记录](docs/cloud_setup.md)

## 环境检查

```bash
python tools/check_env.py
```

首次运行会显示 Python 版本以及 `numpy`、`matplotlib`、`torch` 等包的安装状态。本地已安装 Python 3.14、NumPy、pandas、Matplotlib 和 PyTorch 2.16.0+cpu；本地 PyTorch 只用于张量、autograd 和小模型练习，**OpenPCDet 训练走 W2 的云 Linux GPU 环境**。

本地基础依赖见 `requirements-local.txt`。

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

数据、权重和大文件不进入 Git；W2 训练环境已记录，KITTI 数据下载与 `A_ref` 仍待执行。
