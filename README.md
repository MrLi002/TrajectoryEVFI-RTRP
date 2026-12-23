# TrajectoryEVFI-RTRP · RGB 端点匹配与事件轨迹插帧

基于 [MrLi002/TrajectoryEVFI-Parallel](https://github.com/MrLi002/TrajectoryEVFI-Parallel/tree/1e6fbb5d2d0acaee3a0b9835bdd15eaecc9a17bb) 的完整改进版。输入两张 RGB 图像和其间事件，输出任意目标时刻的中间帧。模型有 16,275,400 个参数。包中不含数据集、权重或已训练成绩。

**两项改进已固定接入网络，沿用原训练命令。** 第一阶段新增窗口自注意力与交叉注意力、双向匹配后的光流传播和传播前辅助监督。第二阶段新增 RGB 特征、端点位移和事件可靠性共同控制的轨迹残差传播。原有并行相关性、三尺度反演、33 通道提示和合成网络保留。见 [设计与公式](DESIGN.md) 和 [验证记录](VALIDATION.md)。

**请从新的保存目录开始训练。** 旧版完整检查点缺少新增参数，不能直接续训或评估。已有合成权重可通过 --synthesis_weights 迁移兼容的合成层。建议先运行下方演示，再对真实数据做单窗口检查。

## 1. 安装与最小测试

在解压后的 TrajectoryEVFI-RTRP 目录运行。可沿用已有的 Python 3.10、PyTorch 2.4.1、NumPy 1.26.4 环境。新环境示例如下。

```bash
conda create -n traj-evfi python=3.10 -y
conda activate traj-evfi
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m unittest -v
```

仅用 CPU 时，把上面安装 torch 的地址改成 https://download.pytorch.org/whl/cpu 。以下命令 Windows PowerShell 和 Linux 均可逐行运行。

```bash
python make_demo.py --root demo
python pipeline.py --dataset bsergb --data_root demo --save_dir train/demo --steps 4 --skips 3 --crop_size 32 --endpoint_epochs 1 --motion_epochs 1 --synthesis_epochs 1 --device cpu
python eval_model.py --dataset bsergb --data_root demo --checkpoint train/demo/synthesis/last.pth --skips 3 --save_root eval/demo --save_pred --device cpu
python infer.py --image0 demo/1_TEST/curve/images/000000.png --image1 demo/1_TEST/curve/images/000004.png --events demo/1_TEST/curve/events --coordinate_scale 32 --checkpoint train/demo/synthesis/last.pth --times 0.22 0.50 0.78 --output predictions/demo --device cpu
```

演示数据使用非均匀帧时间和简单移动圆形。两个分区刻意放置相同样本，仅检查接口、训练与渲染，不能用于报告泛化性能。

## 2. 数据目录与时间戳

| 数据集 | 根目录下的场景路径 | 必要内容 | 默认 skips |
|---|---|---|---|
| bsergb | 3_TRAINING、2_VALIDATION 或 1_TEST 下各场景 | images、events、timestamp.txt | 1、3 |
| hsergb | close 和 far 下的 training 或 test，再下一级为场景 | images_corrected/timestamp.txt、图像、events_aligned | 5、7 |
| gopro | train、val 或 test 下各场景 | images、events_clean_8x_v2 或 events、timestamps_clean_8x_v2.txt | 7、15 |

BS-ERGB 可以直接传 3_TRAINING 或 1_TEST 目录。时间文件在图像目录或场景目录下均可。HS-ERGB 传包含 close 和 far 的根目录，以时间戳长度为准截取图像。训练与验证可通过同一组 `--hsergb_val_scenes close/waving_arms` 留出场景。GoPro 按 240 Hz 生成图像时间，可通过 `--image_fps`、`--time_origin` 或场景内 image_timestamps.txt 指定。帧时间文件默认每行一个递增数字。

事件包使用 x、y、t、p 或 x、y、timestamp、polarity 数组。图像、事件文件名按字典序排序，需补零。BS-ERGB 坐标默认除 32，若已是像素坐标传 `--coordinate_scale 1`。其他数据集默认除 1。独立推理也默认为 1。

- `--clock absolute` 默认事件和图像时间戳共用同一个时间原点。事件时间乘 `--event_time_scale` 后必须与帧时间单位一致。帧用秒、事件用微秒时传 `--event_time_scale 1e-6`。
- `--clock relative` 每个事件包的时间从本包起始帧重新计时。独立推理用该模式时假设输入的各个包覆盖等长时间段。
- `--clock packet` 用于没有可靠事件原点的旧数据，将每包的首末事件线性映射到该包对应区间。BS-ERGB 缺帧时间文件时按等间隔估计。此选项可能失真，实验记录要注明。
- 独立推理只传两端帧覆盖的事件文件，可按顺序列出多个 NPZ，也可以传只含该窗口事件的目录。默认窗口为 [0,1]，真实时间用 `--start` 和 `--end` 指定。查询参数 `--times` 始终在 (0,1) 内。
- `--steps 16 --motion_bins 8` 给轨迹分支提供 16 段、每段 8 个 bin。另一个参数 `--voxel_bins 16` 表示每侧合成事件的通道数。不要把该参数设为 128 来替代运动分段。

## 3. 训练

建议先用 `--max_batches 2` 和各 1 轮的小实验核对实际数据读取，再换新输出目录正式训练。以下轮数、学习率均是起始配置，未经真实数据调优。

```bash
python pipeline.py --dataset bsergb --data_root "/path/bs_ergb" --save_dir train/bs_rtrp --skips 1 3 --skip_bad_frames train --crop_size 256 --batch_size 1 --num_worker 2 --endpoint_epochs 40 --motion_epochs 40 --synthesis_epochs 40
python pipeline.py --dataset hsergb --data_root "/root/shared-nvme/HSERGB_CVPR_FULL" --save_dir train/hs_rtrp --skips 5 7 --crop_size 256 --batch_size 1 --num_worker 2
python pipeline.py --dataset gopro --data_root "/path/GOPRO_Large_all" --save_dir train/go_rtrp --skips 7 15 --crop_size 256 --batch_size 1 --num_worker 2
```

WSL 或 Linux 也可使用脚本。相对路径均按调用时所在目录解释。

```bash
DATASET=bsergb ENDPOINT_EPOCHS=40 MOTION_EPOCHS=40 SYN_EPOCHS=40 WORKERS=2 bash train_model.sh "/path/bs_ergb" train/bs_rtrp --skips 1 3 --skip_bad_frames train
DATASET=hsergb MOTION_MODE=selfsup bash train_model.sh "/root/shared-nvme/HSERGB_CVPR_FULL" train/hs_self --skips 5 7
```

每阶段独立 AdamW 和余弦调度，跨阶段仅载入模型。重复原命令从最近完整 epoch 继续，已完成阶段不会再训练。每轮原子替换 last.pth，默认每 5 轮额外保留一个 epochN.pth，N 从 0 开始。输出包含 settings.json、train.jsonl。修改模型、数据、监督模式或学习率计划时请换输出目录。默认每个窗口随机取一个目标，`--all_train_targets` 展开全部目标。

| 阶段 | 优化内容 | 是否读取真实中间图像 |
|---|---|---|
| endpoint | 双向端点匹配、光度、一致性、平滑和越界惩罚 | 否 |
| trajectory | 时序残差、事件对齐、反演，使用双向 Warp 和轨迹约束 | 是 |
| selfsup | 替代 trajectory，粗层事件多参考补偿、运动一致性、逆流循环 | 否 |
| synthesis | 冻结前两段，仅训练合成及提示注入 | 是 |
| joint | 将重建、运动、端点损失合并微调 | 是 |

若希望运动估计全程不读中间帧，使用 `--motion_mode selfsup --joint_epochs 0`。S3 仍需要真实中间帧。selfsup 是实验性近似，按事件体素各 bin 进行补偿，用段中点的投影近似段内运动，并加入投影密度惩罚。负的对比度项会使总损失小于零。该实现不保证消除事件坍缩。

仅需运动估计时，可以分段运行并在第二段结束。以下示范先保存第 1 轮，再按原计划恢复。

```bash
python train_model.py --dataset bsergb --data_root "/path/bs_ergb" --stage endpoint --save_dir train/manual/endpoint --epoch 40 --stop_after 1
python train_model.py --dataset bsergb --data_root "/path/bs_ergb" --stage endpoint --save_dir train/manual/endpoint --epoch 40 --resume train/manual/endpoint/last.pth
python train_model.py --dataset bsergb --data_root "/path/bs_ergb" --stage selfsup --save_dir train/manual/selfsup --epoch 40 --weights_path train/manual/endpoint/last.pth
python train_model.py --dataset bsergb --data_root "/path/bs_ergb" --stage synthesis --save_dir train/manual/synthesis --epoch 40 --weights_path train/manual/selfsup/last.pth
```

传入 `--synthesis_weights /path/to/old.pth` 可在合成阶段迁移旧 Synthesis 的兼容张量。使用安全权重读取，支持纯参数字典及 model、state_dict、model_state_dict 包装。旧提示层和光流网络跳过，迁移清单见 migration.json。旧的 Synthesis 权重不能直接当作本项目完整模型评估。

## 4. 评估与结果保存

```bash
python eval_model.py --dataset bsergb --data_root "/path/bs_ergb" --checkpoint train/bs_rtrp/synthesis/last.pth --skips 1 3 --save_root eval/bs --save_pred
python eval_model.py --dataset hsergb --data_root "/root/shared-nvme/HSERGB_CVPR_FULL" --checkpoint train/hs_rtrp/synthesis/last.pth --skips 5 7 --save_root eval/hs --save_pred
DATASET=gopro bash eval_model.sh train/go_rtrp/synthesis/last.pth "/path/GOPRO_Large_all" eval/go --skips 7 15
```

默认每个 skip 的步长等于该 skip。测试只计算一次窗口轨迹，逐个生成中间帧。输出 metrics.json（各场景均值与按帧加权的总均值）、frames.jsonl（逐帧 RGB PSNR 和 SSIM）、可选 PNG。图像按 skip 和场景存放，文件名包含起点、目标、终点索引。默认测试包含全部窗口，BS-ERGB 可明确传 `--skip_bad_frames all` 排除已知异常。报告结果时需注明设置。评估默认补零到 64 的倍数并记录来源有效性，可改为 `--pad_mode replicate --pad_multiple 8`。建议先用 `--max_windows 1` 测试单窗口。

## 5. 并行计算与显存

在 RTX 3090 上可运行以下命令。输入为随机张量，不需要数据或权重。用相同的尺寸、时间段数、批量和预热次数比较。默认测量不含磁盘读取的一次轨迹估计和一次目标帧合成。

```bash
python benchmark.py --device cuda --size 256 --steps 16 --batch_size 1 --warmup 3 --repeat 10
```

- **RGB 端点匹配**　两帧一起编码。在 H/8 用同一个相关分数矩阵计算正反向。反向取原始分数的转置，再单独屏蔽无效位置并归一化。大图按查询行切块，反向在线维护最大值、指数和与坐标加权和，等效于跨全部源位置归一化。每块最多 1024 个查询，进一步根据约 96 MiB 的单块分数预算缩小。
- **局部相关**　两个方向合并到 batch，H/4、H/2 两层依次细化，窗口分别有 81 和 49 个偏移。默认 256×256、B=1 时每层各一次并行采样。更大输入在单个候选张量估算超过 256 MiB 时自动按空间位置分块，每块最多 8192 个查询。
- **事件对齐**　合并两个端点方向和每组最多 4 段事件。反向事件同时反转分段、段内 bin 和极性，输出恢复全局时间顺序。空间搜索同样按 8192 和 256 MiB 两项上限决定块宽。末组不足 4 段也能处理。16 段训练可直接使用默认配置。
- **时序与反演**　两个时间方向的 ConvGRU 在每一步用分组卷积计算，保留各自参数与状态。时间步之间仍有前后依赖。当前时刻的两侧投影、两侧特征编码和双向 Warp 合批执行。多个目标时刻共享同一套轨迹和端点图像特征。
- **精度与显存**　训练、评估、推理、测速入口在 CUDA 上自动使用混合精度，CPU 使用 FP32。全局相关分数与坐标归一化使用 FP32。分块预算只约束某个主要临时张量，不能代表总显存。峰值还包括其他特征、优化器和反向传播。建议在真实整图评估时先用 `--max_windows 1`。

## 6. 运动诊断

可以在训练完第一阶段或第二阶段后直接运行。支持本版各阶段检查点。下例使用演示训练生成的文件。

```bash
python eval_motion.py --dataset bsergb --data_root demo --checkpoint train/demo/endpoint/last.pth --skips 3 --save_root eval/motion_s1 --device cpu
python eval_motion.py --dataset bsergb --data_root demo --checkpoint train/demo/trajectory/last.pth --skips 3 --save_root eval/motion_s2 --device cpu
```

输出 motion.json。按 skip 合并两侧有效像素的 RGB 平方误差后计算 PSNR，同时保存 MAE、像素数和覆盖率。该指标衡量源图像坐标系的光度对齐，和最终插帧图像逐帧 PSNR 含义不同。中间帧仅用于度量，端点阶段只统计 endpoint。

| 字段 | 含义 |
|---|---|
| endpoint | 用端点位移采样另一帧，与源帧比较 |
| linear/own、trajectory/own | 各自有效区域内的线性位移或修正位移对齐误差 |
| linear/common/all、trajectory/common/all | 两种预测均未越界的同一批源像素，可直接比较 |
| common/sparse、common/active 后缀 | 在共同区域进一步区分事件稀疏和活跃位置 |

稀疏判据取靠近对应源帧的第一个或最后一个时间段，在源像素周围 3×3 邻域检测非零体素。正负极性抵消也可能被归为稀疏。该划分使用固定输入，不随网络预测变化，不能替代真实运动或遮挡标注。没有有效像素时指标为 null。用 --max_windows 1 快速检查时，限制针对整个命令，多个 skip 中可能只统计第一个。

## 7. 三个数据集的训练示例

在 WSL 或 Linux 的项目根目录使用。按实际磁盘修改目录。默认 40+40+40 轮，联合微调 0 轮，16 段、每段 8 个 bin，合成每侧 16 个 bin，裁剪 256，batch 1。默认第二阶段使用中间帧监督。BS-ERGB 下例只在训练中过滤已知坏帧。比较论文结果时请保持各方法的测试过滤规则一致。

```bash
DATASET=bsergb WORKERS=8 bash train_model.sh "/mnt/d/Users/cxc/Desktop/LJH/dataset/bs_ergb/3_TRAINING" train/bsergb_rtrp --skips 1 3 --skip_bad_frames train
DATASET=gopro WORKERS=8 bash train_model.sh "/mnt/d/Users/cxc/Desktop/LJH/dataset/GOPRO_Large_all_Event" train/gopro_rtrp --skips 7 15
DATASET=hsergb WORKERS=8 bash train_model.sh "/root/shared-nvme/HSERGB_CVPR_FULL" train/hsergb_rtrp --skips 5 7
```

同一阶段恢复使用 --resume，加载本版模型开启新阶段使用 --weights_path，图像评估和推理使用 synthesis 或 joint 目录下的 --checkpoint。训练与测试的时间戳单位、坐标缩放和时间原点应保持一致。
