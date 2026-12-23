# 验证记录

源码基线为 MrLi002/TrajectoryEVFI-Parallel 的 1e6fbb5。本版本在 Linux CPU、Python 3.12、PyTorch 2.4.1+cpu 下验证。训练数据使用 make_demo.py 生成的移动圆形，所有测试权重都只是临时文件。

| 项目 | 结果 |
|---|---|
| python -m unittest -v | 17 项通过，含上游 10 项和新增 7 项 |
| 传播数值 | 打包计算与逐节点 softmax 参考结果及梯度一致 |
| 传播行为 | 检查相似外观、不同运动、不同时间来源、无有效来源、边界及无效补边 |
| 双帧注意力 | 检查交换图像顺序、跨帧梯度、批次隔离和全掩码窗口 |
| 新层梯度 | 端点和轨迹训练中新增可训练层的参数梯度有限且非零 |
| 训练入口 | 小样本 endpoint → trajectory → synthesis → joint 各运行 1 轮，另运行 selfsup 1 轮 |
| 恢复训练 | 端点阶段按两轮计划，第 1 轮后保存，恢复后完成第 2 轮，global_step 从 1 到 2 |
| 运动诊断 | 分别加载 endpoint 和 trajectory 检查点，生成按 skip 统计的 motion.json |
| 独立推理 | 0.22、0.50、0.78 三个时刻输出与评估 PNG 逐字节一致 |
| 默认 16 段 | 256×256 随机输入完成 CPU 前向，64×80 随机输入完成联合损失 FP32 和 CPU BF16 自动混合精度前向与反向检查 |

默认配置总参数 16,275,400，端点 1,197,032，运动及反演 306,950，合成 14,771,418。256×256、batch 1、16 段时，全局 RGB 匹配分数块 1 个，局部 RGB 候选采样块 2 个，事件编码器调用 4 次，事件候选采样块 48 个。benchmark.py 的这些计数只统计上述操作，未计新增注意力与传播内部的分块或反向重算。不能据此推断 GPU 加速比例。

运行 python -m unittest -v 即可复测。完整命令和数据布局见 README.md。PyTorch 2.4.1 的 torch.utils.checkpoint 内部可能产生关于旧版 autocast 接口的 FutureWarning。

本次没有 CUDA 或 RTX 3090 实测，未使用真实 BS-ERGB、HS-ERGB 或 GoPro 数据进行长期训练。合成示例的训练与测试样本重复，只验证流程，不代表真实数据集精度、显存需求和泛化性能。
