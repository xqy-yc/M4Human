# M4Human p3/s3 TMR + HPE 实验结果

运行机器：仙宫云 RTX 4090 D 24GB；数据：完整 M4Human，p3/s3 子集；测试 32,987 帧。

## 1. 结果汇总

| 模型 / 任务 | MVE / mm | MPJPE / mm | MRE / 度 | TE / mm | PCK@50 | PCK@100 | PCK@150 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline HMR | 171.211 | 148.351 | 16.107 | 91.778 | 0.1326 | 0.4388 | 0.6544 |
| TMR (HMR) | 167.505 | 144.177 | 16.780 | 87.928 | 0.1382 | 0.4545 | 0.6702 |
| HPE Joint Head | - | 134.035 | - | - | 0.1646 | 0.4872 | 0.6982 |
| TMR-J (HPE refiner) | - | 122.072 | - | - | 0.2226 | 0.5457 | 0.7424 |

说明：HMR/HPE 的 MPJPE 都来自 22 关节；HMR 行来自 TMR eval 的 SMPL-X 解码关节，HPE 两行来自直接关节头/关节时序精修。TMR 的 MRE 略有变差，但位置、关节和 PCK 指标均改善。

## 2. 方法

- **TMR**：输入 1024 维 baseline 融合特征 + 79 维 baseline SMPL-X 参数；窗口 8；Transformer 时序精修器输出参数残差（约 1.385M 参数）。
- **HPE Joint Head**：在冻结的 baseline 特征 + baseline 参数上训练 22×3 直接关节回归头；仅用 baseline backbone，不再经过 SMPL-X 解码。
- **TMR-J**：在 HPE 关节头预测序列上训练第二个轻量时序精修器（窗口 8），输出 22×3 关节残差。HPE head 和 TMR-J 都只在 p3/s3 训练集上训练，完整测试集评估。

## 3. 文件

服务器路径：`/root/M4Human/`

- `tmr_cache/baseline_eval.json`
- `tmr_cache/tmr_eval.json`
- `tmr_cache/hpe_eval.json`
- `tmr_cache/hpe_tmr_eval.json`
- `tmr_cache/tmr_best.pt`
- `tmr_cache/hpe_head_best.pt`
- `tmr_cache/joint_tmr_best.pt`

新增本地代码：`tmr/hpe_head.py`、`tmr/train_hpe.py`、`tmr/eval_hpe.py`、`tmr/train_joint_tmr.py`。

## 4. 待做

- p1/s3 全量主实验（需要重新训练 baseline + 特征提取 + 各精修器，预计数小时，尚未启动）。
- 多随机种子确认稳定性。
- 多随机种子确认稳定性（已完成 p3 本地/云端各一次，尚未系统化多 seed）。

## 5. p3/s3 鲁棒性（测试集前 1024 帧，同一子集）

服务器文件：`tmr_cache/robustness_p3.csv`

| preset | Baseline MVE | TMR MVE | Baseline MPJPE | TMR MPJPE | HPE head MPJPE | TMR-J MPJPE |
|---|---:|---:|---:|---:|---:|---:|
| clean | 153.361 | 150.815 | 137.485 | 134.897 | 135.429 | 117.661 |
| frame_drop_1 | 166.931 | 165.978 | 148.500 | 146.222 | 146.660 | 123.368 |
| noise_0.1 | 153.436 | 150.904 | 137.547 | 134.945 | 135.446 | 117.745 |
| voxel_mask_0.2 | 157.412 | 156.977 | 139.999 | 138.754 | 138.892 | 119.718 |

## 6. p1/s3 全量数据主结果

配置：`config_baseline_p1_s3.yaml`，train 1 epoch，batch 16，workers 4；
测试集 132,217 帧。baseline checkpoint：
`experiments/exp_20261226_120900/best_model_epoch0.pth`。

| 模型 / 任务 | MVE / mm | MPJPE / mm | MRE / 度 | TE / mm | PCK@50 | PCK@100 | PCK@150 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline HMR | 169.432 | 142.530 | 16.051 | 85.852 | 0.1506 | 0.4573 | 0.6762 |
| TMR (HMR) | 152.738 | 130.322 | 16.052 | 79.346 | 0.1738 | 0.5088 | 0.7200 |
| HPE Joint Head | - | 117.351 | - | - | 0.2350 | 0.5692 | 0.7629 |
| TMR-J (HPE) | - | 109.693 | - | - | 0.2763 | 0.6091 | 0.7878 |

服务器文件：`tmr_cache_p1/baseline_eval.json`、`tmr_eval.json`、
`hpe_eval.json`、`hpe_tmr_eval.json`。

## 7. p1/s3 鲁棒性（测试集前 1024 帧）

服务器文件：`tmr_cache_p1/robustness_p1.csv`

| preset | Baseline MVE | TMR MVE | Baseline MPJPE | TMR MPJPE | HPE head MPJPE | TMR-J MPJPE |
|---|---:|---:|---:|---:|---:|---:|
| clean | 137.804 | 126.460 | 111.807 | 103.232 | 90.948 | 78.298 |
| frame_drop_1 | 151.290 | 144.888 | 123.102 | 117.698 | 101.496 | 88.367 |
| noise_0.1 | 137.825 | 126.498 | 111.808 | 103.199 | 90.971 | 78.335 |
| voxel_mask_0.2 | 143.461 | 135.964 | 117.037 | 110.639 | 95.945 | 83.183 |
