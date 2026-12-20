# W7：最终 B 选择规则（第二 seed 运行前登记）

日期：2026-12-20

## 候选

- **A30-30ep**：全增强、LR 0.003、30 epochs；seed 666 的 Car 3D AP_R40 Moderate = 69.88，
  三类均值 = 54.46。
- **e60-60ep**：全增强、LR 0.003、60 epochs；seed 666 的 Car = 70.42，三类均值 = 54.13。

## 复核

两个候选都用同一训练代码、数据划分、评估器与超参数，仅 seed 改为 **2027** 复跑。
seed 666 已有结果保留；最终每个候选报告两个 seed 的 Car / Pedestrian / Cyclist
3D AP_R40 Moderate 与三类均值，不隐藏差的一次。

## 决策

1. 主比较量是两 seed 的 **Car 3D AP_R40 Moderate 均值**。
2. 只有当 60 epochs 的两 seed Car 均值比 30 epochs **高出至少 0.50 AP**，
   且两 seed 的三类均值不低于 30 epochs 时，才选 60 epochs 为 B。
3. 否则选更简单、更省训练的 **A30-30ep** 作为 B（结论写成“已测配置中保持 baseline”）。
4. 若结果变异很大，不追加挑 seed；只如实报告两个 seed，并把限制写进 M2。

该文件在 seed 2027 训练启动前提交；出结果后只新增结果与判断，不改规则。

结果与最终判定见 [`reports/W7_B_validation.md`](W7_B_validation.md)（未修改以上规则）。
