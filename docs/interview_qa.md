# KITTI PointPillars 项目：12 道问答

用法：先不看答案，每题限时 60–90 秒口述，再对照要点。数字只用实测结果；
记不清的细节宁可说“我需要看日志确认”，不要编造。

## 1. 用一分钟介绍这个项目

**参考答法：** 这是我在 KITTI 3D 检测上的个人项目：用 OpenPCDet 的 PointPillars，
从官方 train 中固定抽 930 帧 mini-train、从随机初始化开始训练，在官方 val 3769 帧上
用 AP_R40、IoU=0.70 评估。起点 A10 的 Car 3D Moderate 是 61.09，30 epochs 的 A30 是
69.88；又做了数据增强单因素消融、学习率和训练预算对照，最后用两个 seed 验证，选定
全增强、LR 0.003、60 epochs 的 B，两 seed Car 均值 70.89。官方预训练 A_ref 的
78.42 是上界参照，不是我这套随机初始化训练的对照提升。项目重点是可复现、口径一致、
如实报告局限，而不是宣称 SOTA。

## 2. 为什么选 PointPillars？讲讲结构

PointPillars 把点云按 x-y 平面划成 pillars，每个 pillar 内用简化 PointNet 编码
（逐点 MLP + max pooling 得到固定维度特征），再 scatter 回 BEV 伪图，用 2D CNN
backbone + FPN/deblock 上采样，最后接 anchor-based 3D detection head 回归类别、
box 和方向，后处理 NMS。选它是因为只用 LiDAR、结构清晰、是 KITTI 3D 的经典基线，
在速度和精度之间有代表性；本项目只做这一条模型线，便于控制变量，不换模型家族。

## 3. 数据怎么划分？怎么避免数据泄漏？

KITTI 官方 train/val：用固定 seed 42 从 official train 抽 930 帧作为 mini-train，
官方 val 3769 帧只用于评估，test 没有公开标签所以不用。A_ref、A10、A30、W5、W6、W7
全部用同一套 val。调参、选 B 都只看 val，没碰 test。A_ref 用官方 PointPillars
预训练 checkpoint 只做评估；A30/B 是随机初始化自己训练，两者初始化不同，不能当作
“我的方法比预训练强/弱了多少”的方法论结论。

## 4. 评估指标是什么？AP_R40 和 R11 有什么区别？

用 KITTI 官方 val 3769 帧，3D/BEV AP_R40、IoU=0.70，主要看 Car 3D Moderate；
同时报告 Pedestrian、Cyclist 和 Easy/Moderate/Hard。AP_R40 是 40 点召回插值，
R11 是 11 点；OpenPCDet README 的 Model Zoo 多数是 R11，不能和我们的 R40 直接比较。
我们的 A_ref 是在同一套脚本、同一口径下重算出来的，所以它是可比参照，数值本身
不直接对应 README 的 77.28 等 R11 表。AP 是 official KITTI Python evaluator 计算的；
最终指标来自 `reports/W7_B_metrics.json` 等。

## 5. PointPillars 的输入和输出是什么？坐标怎么处理？

输入是 KITTI `.bin` 每帧 N×4（x、y、z、intensity）LiDAR 点云；在 LiDAR 坐标系做
voxel/pillar 化，网络输出每个 anchor 的类别概率、中心/尺寸/朝向的编码。
后处理 decode、按分数阈值过滤、每个类别 NMS（OpenPCDet 配置 NMS 阈值 0.01、
pre_max 4096、post_max 500）。gt_boxes_lidar 顺序是 x,y,z,l,w,h,yaw。
可视化里我按 `[x,y,z,l,w,h,yaw]` 画 BEV 框只是辅助阅读，不是评估匹配。

## 6. A_ref、A10、A30、B 为什么差这么多？

- A_ref 是官方 PointPillars 预训练权重，只在 val 上评估，Car 3D Moderate 78.42；
  它训练的数据/轮数远多于我们，代表强预训练参照。
- A10：930 帧、随机初始化、10 epochs，Car 61.09，说明训练闭环通了但还没训够。
- A30：同配置 30 epochs，Car 69.88，比 A10 高 8.79。
- B=e60：同配置 60 epochs，两 seed Car 70.42 / 71.35，均值 70.89；
  比 A30 两个 seed 均值 69.70 高 1.19。
不能把 A_ref 与本项目 B 的差当作算法创新，因为初始化与训练数据预算都不同；
也不能把 A30/B 写成超过预训练或 SOTA。

## 7. 数据增强消融发现了什么？为什么 gt_sampling 影响那么大？

以 A30 为基线、一次只去掉一种增强，每个 30 epochs、同 seed 666：
去掉 gt_sampling：Cyclist 3D Moderate 55.06→3.24、Car 69.88→57.24；
去翻转：Cyclist −8.54；去旋转：Cyclist −12.45、Car −3.11；
去缩放：三类均值只降 2.53，影响最小；只留 gt_sampling、去掉所有几何增强：
三类均值 −31.07。gt_sampling 会从 GT 数据库采稀疏或远处目标补进当前帧；
930 帧里 Cyclist 本来很少，采样补齐对其监督很关键，去掉后平均预测对象数也从
27.427 掉到 10.467。该实验是单 seed，方向清楚但不作统计显著性结论。

## 8. 为什么认为 60 epochs 的 B 更好？怎么避免 cherry-pick？

W6 在 seed 666 上看到 60 epochs 的 Car 从 69.88 到 70.42，但 Cyclist 51.48、
均值 54.13 低于 30 epochs 的 55.06 / 54.46，是混合信号。因此我先把选择规则写进
`W7_b_protocol.md`：再用 seed 2027 复跑两个候选；只有 60 epochs 的 Car 两 seed
均值至少高 0.50 且三类均值不下降才选它。结果 seed 2027：A30 Car 69.52，e60 Car
71.35；两 seed 均值 e60 70.89 vs A30 69.70（+1.19），三类均值 54.98 vs 53.33
（+1.65），所以选 B=e60。只有 2 个 seed，这遵循事先规则，但不等于显著性检验。

## 9. 评估器出了什么问题？怎么相信你的数字？

OpenPCDet 的 KITTI Python evaluator 用 numba CUDA 做旋转 IoU；在 Featurize 上推理
和 result.pkl 保存都成功，进入 evaluator 就 segmentation fault；最小复现也崩。
我在 `tools/eval_kitti_from_result.py` 中避免导入 numba.cuda，并用 OpenPCDet 已编译
的 CPU `boxes_bev_iou_cpu` 实现旋转框 BEV IoU，按 official evaluator 的 criterion
接口返回。用 OpenCV `intersectConvexConvex` 对随机 30×25 旋转框做了自测，最大绝对
面积误差 0.00732（float32 量级），低于阈值 0.02。A_ref/A10/A30/W5/W6/W7/B 都使用
同一套回退评估，因此横向比较一致。它不能等同于修复官方 CUDA evaluator；限制写进
每个报告。

## 10. 环境搭建过程中解决了哪些工程问题？

云实例 RTX 4090、CUDA 12.1、PyTorch 2.2.2+cu121；spconv 2.3.8 的编译需要
`TORCH_CUDA_ARCH_LIST=8.9`、限制并行；OpenPCDet 0.6.0 的若干数据集入口因缺 SDK
裁剪；NumPy 被 pip 升级到 2.x 后与 torch 2.2.2 不兼容（`from_numpy` 报错），
固定回 1.26.4；opencv 也固定到 4.11 headless。KITTI 数据用 aria2c 多连接下，
解压后 velodyne/image_2/calib/label_2 各 7481 帧；缺可选 road planes，
配置里 `USE_ROAD_PLANE: False`。这些在 `docs/cloud_setup.md`、`docs/data_card.md`
有记录。

## 11. 推理延迟多少？部署验证做到哪一步？

B 的 seed 666 和 seed 2027 都用训练结束时同一 60 epochs checkpoint 在 RTX 4090
上重新加载并跑了 3769 帧 val：batch 4、943 个 batch；日志时间差分别约 97.747 s
和 127.467 s，折合 25.93 / 33.82 ms/帧（38.56 / 29.57 FPS），两 seed 平均 29.88 ms/帧。
这是含数据加载/预处理与后处理/NMS 的端到端计时，不是纯 GPU forward microbenchmark。
我还验证了 seed 666 的 91,433 个 NMS 后预测：帧 ID 与 val info 顺序一致、无 NaN/Inf，
平均 24.259 个/帧。没有做 ONNX/TensorRT、量化、CPU、多并发压测，所以只能叫
研究级推理验证，不能声称车载实时可用。详见 `reports/W8_deployment.md`。

## 12. 这个项目你本人做了什么？局限和下一步是什么？

我做了数据划分和数据卡、云端 OpenPCDet 环境搭建、训练/评估闭环、评估器 CUDA 崩溃
的 CPU 旋转 IoU 回退与自测、A_ref/A10/A30 基线、W5 单因素增强消融、W6 学习率/
训练预算对照、W7 预注册规则下的双 seed 复核和 B 选择、预测完整性检查与 BEV 可视化；
没有改 PointPillars 算法本身，不宣称新方法。局限：930 帧小样本、两个 seed、
单一数据集、从零训练仍明显弱于官方预训练、Cyclist 波动大、未做全量 train/test、
未做部署导出。下一步若要工程化：补全量训练和更多 seed、修复/对齐官方 evaluator、
导出与独立延迟 benchmark、做时序融合/类别不平衡实验。
