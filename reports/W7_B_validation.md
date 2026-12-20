# W7：用 seed 2027 复核并选定 B

日期：2026-12-20
决策规则在第二 seed 运行前登记于 [`reports/W7_b_protocol.md`](W7_b_protocol.md)。

## 候选与复核

两个候选均从随机初始化开始，使用 930 帧 mini-train、全增强、LR 0.003、batch size 4；
只改训练 epochs。seed 666 的已有结果来自 A30/W6，seed 2027 用
[`tools/train_with_seed.py`](../tools/train_with_seed.py) 只替换 OpenPCDet 的基础 seed，
其余代码路径、数据、评估器不变。

### 逐 seed 结果：3D AP_R40 Moderate（%）

| 候选 | seed 666 Car / Ped / Cyc | seed 2027 Car / Ped / Cyc | 两 seed 均值 Car / Ped / Cyc | 三类均值 |
|---|---|---|---|---:|
| A30-30ep | 69.88 / 38.43 / 55.06 | 69.52 / 36.51 / 50.56 | 69.70 / 37.47 / 52.81 | 53.33 |
| **e60-60ep** | 70.42 / 40.49 / 51.48 | 71.35 / 39.88 / 56.22 | **70.89 / 40.19 / 53.85** | **54.98** |

两 seed 样本标准差（Car）：A30 ±0.25，e60 ±0.66。
完整 3D/BEV Easy/Moderate/Hard 四组结果见
[`reports/W7_B_metrics.json`](W7_B_metrics.json)。

![W7 两个候选的双 seed 对比](../figures/w7_b_seed_comparison.png)

## 按预注册规则判定

- e60 的两 seed Car 均值 70.89 − A30 的 69.70 = **+1.19 AP**，≥ 0.50 门槛；
- 三类均值 54.98 − 53.33 = **+1.65 AP**，没有下降；
- 且 Car 在两个 seed 上都是 e60 更高（+0.54 与 +1.83），方向一致。

因此 **B = e60：全增强、LR 0.003、60 epochs、batch size 4，随机初始化**。
对应配置为 [`configs/B_final.yaml`](../configs/B_final.yaml)（与
`configs/tuning/tune_lr003_e60.yaml` 相同）。

**B 的主指标：Car 3D AP_R40 Moderate = 70.89（两 seed 均值；70.42 / 71.35）。**
三类均值 54.98（由表中两位小数均值求平均）。相对 seed-666 的 30 epochs A30 单次 69.88 提高 1.01 AP，
但相对两 seed A30 均值提高 1.19 AP。

## 限制

- 只有两个 seed；体现的是 seed 方向一致性，不是显著性检验。
- e60 的 Cyclist 两个 seed 为 51.48 / 56.22，波动较大；Pedestrian 两 seed 为
  40.49 / 39.88。两 seed 均值均高于 A30，但单 seed 的 Cyclist 曾在 seed 666 低于 A30。
- 仍是 930 帧 mini-train、内部 val 的受控结果；不是全量 KITTI，不能与预训练 A_ref
  直接比较，也不能写成 SOTA。
- 工程备注：W7 的第一次 seed-2027 尝试因 wrapper 向 `set_random_seed` 多传参数在入口
  报错，未进入训练；修正（commit `c477907`）后重跑。表中 seed 2027 结果是修正后的真实运行。
