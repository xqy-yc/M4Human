# M4Human 在 Windows 11 + RTX 5070 Laptop (8 GB) 上的运行说明

## 1. 已配置好的环境

- Conda 环境名：`m4human`
- Python 解释器：`C:\Users\34793\.conda\envs\m4human\python.exe`
- Python 版本：3.10.22
- PyTorch：`2.8.0+cu128`（CUDA 12.8 编译，包含 Blackwell `sm_120`，可用于 RTX 5070 Laptop）
- torchvision：`0.23.0+cu128`
- torchaudio：`2.8.0+cu128`
- 关键依赖：`numpy 1.26.4`、`smplx 0.1.28`、`trimesh 5.2.4`、`matplotlib 3.7.5`、
  `scipy 1.13.1`、`pandas 2.2.3`、`scikit-learn 1.3.2`、`Pillow 9.5.0`、
  `PyYAML 6.0.4`、`tqdm 4.70.1`
- 新安装：`lmdb 1.7.3`、`msgpack 1.1.1`、`imageio 2.37.0`、
  `opencv-python-headless 4.10.0.84`

说明：`m4human` 是从你机器上已经验证可用的 `gmd` 环境克隆的，因此复用了同一套
CUDA 12.8 / PyTorch 2.8 组合，避免 Blackwell 显卡上的版本不兼容问题。

数据集位置（程序已能直接识别）：

```text
D:\code\M4Human-main\m4human\rf3dpose_all\
```

SMPL-X 模型位置：

```text
D:\code\M4Human-main\models\smplx\SMPLX_{MALE,FEMALE,NEUTRAL}.npz
```

## 2. PyCharm 配置

1. 用 PyCharm 打开项目目录：`D:\code\M4Human-main`
2. 打开 `File -> Settings -> Project: M4Human-main -> Python Interpreter`
3. 点击 `Add Interpreter -> Add Local Interpreter...`
4. 选择 `Conda Environment -> Use existing environment`
5. 选择以下解释器（或同名 conda 环境 `m4human`）：
   `C:\Users\34793\.conda\envs\m4human\python.exe`
6. 确认后，PyCharm 右下角应显示 `m4human`。

## 3. 先跑快速验证（推荐）

在 PyCharm 中右键运行 `run_smoke.py`，或命令行执行：

```powershell
cd D:\code\M4Human-main
C:\Users\34793\.conda\envs\m4human\python.exe run_smoke.py
```

`run_smoke.py` 会自动使用 `config_smoke.yaml`，只跑：

- 训练 2 个 batch
- 验证 2 个 batch
- 测试 2 个 batch
- 保存 checkpoint、`results.csv`、`results_best.csv` 和日志

耗时约 20~40 秒。成功后最后会看到：

```text
Model improved on test MVE ...
Training complete.
```

输出目录形如：

```text
D:\code\M4Human-main\experiments\exp_YYYYMMDD_HHMMSS\
    train_test.log
    results.csv
    results_best.csv
    best_model_epoch0.pth
    test_epoch_1\
```

本次已经实际跑通并保留了一份验证输出：
`D:\code\M4Human-main\experiments\exp_20261217_212627\`

## 4. 完整训练

在 PyCharm 中右键运行 `run_train.py`，或命令行执行：

```powershell
cd D:\code\M4Human-main
C:\Users\34793\.conda\envs\m4human\python.exe run_train.py
```

`run_train.py` 使用 `config.yaml`，原始设置为：

- 模型：`RT-Mesh`
- 模态：`rawImage_XYZ`
- 数据：`p1` 全量，`s3` 跨动作划分
- 训练轮数：100

注意：完整 `p1` 数据训练量非常大，在 8 GB 显存的笔记本上会跑很久。只是验证流程
请用 `run_smoke.py`。如果要缩短训练，可以修改 `config.yaml`：

```yaml
train:
  epochs: 1
  max_batches: 20     # 只跑 20 个 batch 调试
dataset:
  scale: 'p3'         # 使用 25% 数据
```

## 5. 为适配你的机器所做的修改

### 已修改

- `config.yaml`
  - `cached_root` 改为 `m4human/`（相对于该配置文件所在目录解析）
  - `batch_size` 从 64 改为 4（原值在 8 GB 显存上会 OOM）
  - 新增 `num_workers: 0`（Windows 上多进程 DataLoader 更容易出问题）
  - 新增 `max_batches`（0 表示完整训练，可用于快速调试）
  - `plot_gif` 改为 `false`（避免测试阶段生成 GIF 拖慢或出错）
- `main1_multigpu_clean.py`
  - 单卡时不初始化 DDP（Windows 没有 NCCL）
  - 单卡时使用普通随机/顺序采样器，不再强制 `DistributedSampler`
  - 配置文件以 UTF-8 读取（Windows 默认 GBK 会报中文/破折号解码错误）
  - 配置里的相对路径按配置文件所在目录解析
  - 模型类改为按需导入，使用 RT-Mesh 时不再要求安装 `pointnet2_ops`
  - 新增 `num_workers`、`max_batches`、`eval.max_batches` 配置项
  - 默认配置文件与实验输出路径按脚本所在目录定位
  - 加载测试权重时使用 `map_location="cpu"`，并检查权重文件是否存在
- `dataset/dataset_config_clean.py`
  - 读取 `config.yaml` 时指定 UTF-8 编码
- `sources/evaluation_module_pc_multigpu.py`
  - `evaluate()` 支持 `max_batches` 参数，便于快速验证
- 新增 `config_smoke.yaml`、`run_smoke.py`、`run_train.py`

### 未改动

- 模型结构、损失函数、指标计算逻辑均未改动
- `dataset/m4human_dataset.py` 的数据加载逻辑未改动

## 6. 注意事项

1. 当前已验证可运行的是 `RT-Mesh`（默认配置）。
2. `radar_points + P4Transformer` 需要 CUDA 扩展 `pointnet2_ops`，它在 Windows 上需要
   单独编译，本次没有安装；不要把 `model.modality` 改成 `radar_points`。
3. `RETR` 还需要额外依赖（如 `pymanopt`），且与当前 torchvision 版本可能存在兼容问题，
   本次未启用、未验证。
4. `batch_size: 4` 已在 8 GB 显存上验证可训练；如果以后改大导致 OOM，请改回 4 或 2。
5. 如果 PyCharm 里运行报 `ModuleNotFoundError: pointnet2_ops`，说明解释器或配置被改成了
   `P4Transformer`/`radar_points`，请恢复为 `RT-Mesh` + `rawImage_XYZ`。
6. `dataset/dataset_config_clean.py` 内部做数据划分时仍会读取项目根目录的 `config.yaml`
   的 `dataset` 部分；如果修改数据划分参数，请同时保证 `config.yaml` 和
   `config_smoke.yaml` 中的 `dataset` 部分一致。

## 7. 常见问题

### PyCharm 报 `Environment 'C:\Users\34793\.conda\envs' not found`

原因通常是：

- 选择解释器时选到了父目录 `C:\Users\34793\.conda\envs`，它只是存放环境的文件夹，
  不是环境本身；环境应该是 `C:\Users\34793\.conda\envs\m4human`。
- 或者之前在 PyCharm 里误点了“新建环境”，生成了一个名为 `M4Human-main` 的环境
  （Python 3.15.3，里面没有 torch）。该环境在 PyCharm 里的记录缺少环境路径，于是
  PyCharm 回退到 `...\.conda\envs` 并报“找不到环境”。

解决方法：

1. 关闭 PyCharm 后重新打开项目（本次已经把项目配置改为指向 `m4human`）。
2. 如果仍然不对，进入 `Settings -> Project -> Python Interpreter -> Add Interpreter
   -> Add Local Interpreter`：
   - 最稳妥的方式：选择 **System Interpreter**，直接指定
     `C:\Users\34793\.conda\envs\m4human\python.exe`；
   - 或者选择 **Conda Environment -> Use existing environment**，在下拉框里选择
     **`m4human`**（小写），不要选 `M4Human-main`，也不要选 `envs` 文件夹。
3. 确认解释器显示的是 **Python 3.10.22**。
4. 在 PyCharm Terminal 里验证：

   ```powershell
   C:\Users\34793\.conda\envs\m4human\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```

   应输出 `2.8.0+cu128 True`。

5. 误建的 `M4Human-main` 环境如果不需要，可以在关闭 PyCharm 后删除：

   ```powershell
   conda env remove -n M4Human-main -y
   ```

   注意不要删错成小写的 `m4human`。
