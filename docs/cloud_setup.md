# W2 云端 GPU 环境记录

日期：2026-12-20  
实例：Featurize 按量 RTX 4090 24GB（实例 ID 和凭证不入库）

## 已验证版本

| 组件 | 版本 / 状态 |
|---|---|
| Python | 3.11.8 |
| PyTorch | 2.2.2+cu121，`torch.cuda.is_available() == True` |
| nvcc | 12.1.105 |
| spconv | spconv-cu121 2.3.8 |
| NumPy | 1.26.4（必须固定在 1.x；PyTorch 2.2.2 由 NumPy 1.x 编译） |
| numba / llvmlite | 0.61.2 / 0.44.0 |
| OpenCV | opencv-python-headless 4.11.0.86 |
| OpenPCDet | 0.6.0+233f849，编辑安装 |

## 安装顺序

```bash
# 1. 最小 CUDA 工具链；不要直接装 cuda-toolkit 元包，
#    它会拉 nsight-compute 和 libcublas-static 两个大包。
conda install -y -c nvidia/label/cuda-12.1.1 cuda-nvcc=12.1.105 cuda-cudart-dev
conda install -y -c nvidia/label/cuda-12.1.1 cuda-libraries-dev=12.1.1

# 2. conda 的库在 lib/；PyTorch 扩展构建会找 lib64/
ln -s $CONDA_PREFIX/lib $CONDA_PREFIX/lib64
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$LD_LIBRARY_PATH

# 3. 预编译 spconv 轮子
python -m pip install spconv-cu121==2.3.8

# 4. OpenPCDet 运行依赖
python -m pip install easydict scikit-image tensorboardX pyquaternion numba llvmlite opencv-python-headless SharedArray

# 5. 固定 NumPy 1.x 兼容栈（pip 自动装 NumPy 2.x 会让 torch 2.2.2 报错）
python -m pip install "numpy==1.26.4" "numba==0.61.2" "llvmlite==0.44.0"
python -m pip install "opencv-python-headless==4.11.0.86"
```

## OpenPCDet 只保留 KITTI 数据集入口

OpenPCDet master 的 `pcdet/datasets/__init__.py` 会无条件导入 nuScenes、Waymo、
Argoverse2 等数据集，导致只跑 KITTI 也必须安装 `av2` 等大量可选 SDK。
本次仅在云端副本中裁剪入口，原始文件备份为 `/tmp/datasets_init.py.bak`。

```bash
cd /home/featurize/work/OpenPCDet
cp pcdet/datasets/__init__.py /tmp/datasets_init.py.bak
sed -i -E '/nuscenes|waymo|pandaset|lyft|once_|argo2/d; /NuScenesDataset|WaymoDataset|PandasetDataset|LyftDataset|ONCEDataset|Argo2Dataset/d' pcdet/datasets/__init__.py
```

## 编译 CUDA 扩展

```bash
cd /home/featurize/work/OpenPCDet
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$LD_LIBRARY_PATH
export TORCH_CUDA_ARCH_LIST="8.9"   # RTX 4090, sm_89
export MAX_JOBS=4
python -m pip install -e . --no-deps --no-build-isolation
```

曾遇到并已解决的错误：

- `cusparse.h: No such file or directory`：补装 `cuda-libraries-dev=12.1.1`。
- `ModuleNotFoundError: No module named 'av2'`：裁剪数据集入口，只保留 KITTI。

## 验证结果

```text
spconv 2.3.8 torch 2.2.2+cu121 12.1 True
pcdet 0.6.0+233f849
KittiDataset True
models import OK
CUDA ops import OK
```

## 存储约定

- `/home/featurize/work`：云端同步盘，代码和重要日志放这里，但读写慢、有配额。
- `/home/featurize/data`：本地高速盘，KITTI 原始数据放这里；实例释放后会删除。
- 后续的 KITTI 数据准备与 A_ref、A10/A30、W5–W8 实验见 [`reports/M2.md`](../reports/M2.md)；本页只记录 W2 的环境搭建。
