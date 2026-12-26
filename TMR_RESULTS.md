# TMR 可行性实验记录

## 目的

在冻结的 RT-Mesh baseline 之上，验证“长时序运动精修（Temporal Motion Refiner, TMR）”是否能改善人体姿态/网格结果。

## 实验设置

- 数据：M4Human `p3` + `s3` 划分
- 测试集：32,987 帧
- baseline：`experiments/exp_20261225_190936/best_model_epoch0.pth`
- baseline 输入特征：1024 维融合特征
- baseline 每帧输出参数：`betas(10) + pose_body(63) + root_orient(3) + trans(3)`
- TMR 输入：过去 8 帧的 baseline 特征 + baseline 参数
- TMR 输出：当前帧参数的残差
- TMR 参数量：约 1.385M
- 训练：p3 train，p3 val 做早停；测试使用完整 p3 test
- 单随机种子（42）

## 结果

| 模型 | MVE / mm | MPJPE / mm | MRE / 度 | TE / mm | Gender Acc | PCK@50 | PCK@100 | PCK@150 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 171.21 | 148.35 | 16.11 | 91.78 | 0.8283 | 0.1326 | 0.4388 | 0.6544 |
| TMR (window=8) | **166.61** | **143.85** | 16.64 | **87.74** | 0.8283 | **0.1410** | **0.4530** | **0.6699** |
| 变化 | -4.60 | -4.50 | +0.54 | -4.04 | 0 | +0.0084 | +0.0142 | +0.0155 |

baseline 指标由同一份缓存、同一套评估脚本重新计算，与原有结果一致（MVE 171.2106、MPJPE 148.3507）。

## 结论

TMR 在首个可行性实验中带来了稳定的小幅提升：

- MVE 降低约 4.60 mm
- MPJPE 降低约 4.50 mm
- TE 降低约 4.04 mm
- PCK@100 提升约 1.4 个百分点
- 关节旋转误差 MRE 略微变差

因此，**TMR 方向初步可行**，至少比之前输入层 MTE 的结果更积极。

限制：

- 只跑了一个随机种子；
- TMR 在验证集上第 1 个 epoch 最好，之后出现过拟合，需要更强的正则化/更合理的早停；
- 只测试了 window=8，后续可以比较 window=4/8/16；
- baseline 本身只训练了有限的 epoch，特征质量还会影响 TMR；
- 只评估了 p3+s3，需在 p2/p1 或 s1/s2 上复核。

## 下一步建议

1. 对 TMR 增加 dropout/weight decay，或冻结部分输入特征，缓解过拟合；
2. 跑多个随机种子确认提升是否稳定；
3. 对比 window=4/8/16，以及只用参数 / 只用特征 / 特征+参数；
4. 增加速度一致性损失，观察 MRE 和各指标；
5. 如果稳定，再加入 PCK/鲁棒性完整实验并整理进论文。

## 代码位置

- `tmr/precompute_features.py`：从冻结 baseline 提取逐帧特征和预测参数
- `tmr/model.py`：TemporalMotionRefiner
- `tmr/train_tmr.py`：TMR 训练
- `tmr/eval_tmr.py`：TMR 评估（支持 baseline 模式）
