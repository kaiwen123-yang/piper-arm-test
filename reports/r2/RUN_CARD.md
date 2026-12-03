# R2 · Panda 推方块视觉策略

状态为 `completed`。训练与官方选模从北京时间 2026-12-03 16:22:22 持续到 17:11:59；正式 100 回合评价于 17:18:23 完成。模型、数据、失效类别与两份归档见[本线结果](RESULTS.md)。

| 项目 | 本次登记 |
|---|---|
| 实验编号、协议 | `R2-DP-RGB-PushCube-s1`，`official_reproduction`。单训练种子预实验。 |
| 问题 | 用 100 条运动规划示范训练的官方 RGB Diffusion Policy 能否从正常初态将方块推到目标区？ |
| 来源 | 本仓起点 `79105ea`。ManiSkill `62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3`，训练器 `examples/baselines/diffusion_policy/train_rgbd.py`。演示版本、超参数、选模和全部评价初态见[冻结配置](../../configs/r2/nominal.json)。 |
| 环境 | d54，项目专用 Python 3.12 venv，只读使用宿主 PyTorch 2.8.0+cu128。SAPIEN 3.0.3、CPU PhysX、NVIDIA Vulkan 渲染。Vulkan loader 仅解包在项目目录。依赖约束见[安装配置](../../configs/r2/constraints.txt)。 |
| 数据 | `haosulab/ManiSkill_Demonstrations` 的 `PushCube-v1/motionplanning`。原始命令为 Panda 七关节位置目标和夹爪，官方回放从原始第一帧一次性恢复初态，随后逐步施加命令并转换成末端控制。按输入顺序使用前 100 条成功转换，保留失败 ID。 |
| 策略输入 | 固定机位 RGB 128 × 128，加官方本体输入和 TCP 位姿。每次取已获得的两帧；RGB 除以 255。物体真值和目标真值仅写入独立诊断记录。 |
| 动作 | Panda 的 `pd_ee_delta_pos`，3 维相对当前 TCP 的平移和一维夹爪，平移以机器人基座坐标表达。正常化的平移输入 [−1,1] 映射至每轴 [−0.1,0.1] m，再由 IK 与 PD 执行。预测 16 步，执行其中 8 步后再观察。 |
| 训练 | seed 1，批大小 256，30,000 次 AdamW 更新，初始学习率 0.0001，固定官方余弦调度与 EMA。每 5,000 个迭代标签运行官方 100 回合选模，沿用脚本迭代标签 0 和 30,000 的行为。W&B 关闭。 |
| 检查点 | 首选官方首次达到最高 `success_at_end` 的 EMA 权重。所有选模回合末成功率均为零时取预算末权重。主动增加每 5,000 步权重留档和最终权重写出。官方 checkpoint 包含 `agent` 和 `ema_agent`；恢复训练需要另外恢复优化器、调度器、EMA、RNG、采样器与进度。 |
| 正式评测 | 固定种子 57000–57099，每回合 `reset(seed=...)` 后运行 100 步，忽略途中成功终止信号，保留途中成功和回合末成功。随机扩散按配置冻结的 5 个种子一批传播。用实际回合记录绘制结果，成功比例给出 Wilson 95% 区间。所有视频从 reset 到第 100 步，所有动作与反馈均存档。 |
| 成功条件 | 回合末方块与目标的平面距离小于 0.1 m，且方块中心 z 小于 0.025 m，使用任务源码判定。连续 XY 误差补充评判。 |
| 适应预算 | 0 回合，冻结权重推理。 |
| 运行入口 | 独立 tmux `piper-r2`，在 d54 仓库根执行 `bash scripts/r2/train_and_evaluate.sh`。数据重放、训练、正式评估分别保存实际 argv、工作目录、起止时间、退出码和进程树资源采样。见[驱动脚本](../../scripts/r2/train_and_evaluate.sh)与[正式评测实现](../../scripts/r2/formal_eval.py)。 |
| 与 PPO 的关系 | 官方 PPO 的预设为 8 维关节增量和 50 步时限。本次首轮主线采用上述四维末端动作与 100 步时限。 |
| 本轮物理平台 | 表中行为来自公开 Panda 模拟。Piper H 现场运动属于后续硬件迁移阶段。 |
