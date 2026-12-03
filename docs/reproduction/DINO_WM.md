# R4：DINO-WM 官方视觉世界模型与规划机制复现

核查日期：2026-12-03。本文是 `piper-arm-test` 总计划的复现附录；本轮仅核对官方代码、公开资产目录及小型配置文件，没有安装运行环境、完整下载训练集或模型、运行训练、运行规划或连接机械臂。

## 1. R4 在主计划中的位置

**在首轮策略复现、设备观测与动作语义核查形成结果后，把 R4 作为可并行推进的正式复现任务：先用官方 PushT 数据和预训练模型检验视觉特征预测及 CEM 规划，再在一个官方任务上重新训练世界模型。** 它为后续“利用交互历史推断未知条件、预测候选动作后果并改善操作”提供世界模型基线和机制理解。

R4 的直接成果应是能够解释、复跑、审计的官方任务结果，以及后续迁移需要补齐的接口与实验差距。以下界限必须保留：

- PushT 是平面仿真中的推动任务；在 PushT 上成功，不代表已经迁移到 Piper 的三维操作、腕部视角或 RGB-D 观测。
- DINO-WM 的这套实现训练动作条件视觉特征预测器，规划时搜索动作。这里的 `zero-shot planning` 不能解释成“无需 Piper 数据即可驱动 Piper”，也不能解释成“已实现未知物理参数的在线辨识”。
- MPC 会利用新观测重新规划，但本次核查的规划路径没有在执行中更新世界模型参数。不能把“闭环重新规划”和“在线物理适应”合并命名。
- R4 应当进入总计划的可执行复现清单，不应只作为未来阅读文献；同时，它不替代主线研究假设，也不单凭增加一个世界模型模块就构成创新。

## 2. 官方来源和冻结版本

| 项目 | 核查结果 |
|---|---|
| 作者项目页 | https://dino-wm.github.io/ |
| 官方代码 | https://github.com/gaoyuezhou/dino_wm |
| 冻结提交 | `0a9492fa12044b852ae9e001cc74604b79c8bb0c` |
| 提交信息 | `add checkpoints`，2025-03-24 |
| 论文入口 | https://arxiv.org/abs/2411.04983 |
| 数据与权重入口 | https://osf.io/bmw48/?view_only=a56a296ce3b24cceaf408383a175ce28 |

本次通过 GitHub 分支信息、`git ls-remote` 和本地只读克隆的 `git rev-parse HEAD` 交叉确认提交。没有使用搜索结果中的 `world-model-2026` 等第三方 fork。

下面的方法和命令依据是这一提交的实际代码及发布配置；不把代码实现差异自动归因于论文文字。论文中的具体数值、实验设置及其是否与公开 checkpoint 完全一致，仍须在正式结果卡中逐项对照。

## 3. 数据和权重：实际核到了什么

通过作者 README 中的 OSF 入口及其公开 API，已核实下列发布文件的名称、大小、下载地址和服务端 SHA-256：

| 资产 | 压缩文件字节数 | OSF 发布的 SHA-256 |
|---|---:|---|
| `datasets/pusht_noise.zip` | 2,785,304,515 | `442f5dee246edf670964ed7bdecd248683cd6d00580fa0e4d458abb53f92da08` |
| `checkpoints/outputs.zip` | 953,204,628 | `425b0d8c2a4194d3ec996b553575f69409aa5714176b063d8401789db9179482` |

官方下载地址：

- PushT 数据：https://osf.io/download/k2d8w/?view_only=a56a296ce3b24cceaf408383a175ce28
- 预训练模型包：https://osf.io/download/xvzs4/?view_only=a56a296ce3b24cceaf408383a175ce28

此外，使用有限字节 HTTP Range 读取了权重压缩包的中央目录和其中约 2 KB 的 PushT 配置。目录实际包含：

```text
outputs/pusht/hydra.yaml
outputs/pusht/checkpoints/model_latest.pth
```

模型文件的压缩前大小为 **377,929,744 字节**。目录也包含 PointMaze 和 Wall 模型；Wall 的实际目录为 `outputs/wall_single/`，因此不要把 README 的 `model_name=wall` 示例直接视为已核准的 Wall 命令。本附录只执行 PushT 路线。

已读取的 PushT 发布配置确认为：224 像素输入、`frameskip=5`、`num_hist=3`、`num_pred=1`、冻结 `dinov2_vits14`、100 epochs、有效 batch size 32。其数据路径仍然保留 `${oc.env:DATASET_DIR}/pusht_noise`，可以通过环境变量定位本地数据，不需要改写作者的模型配置。发布配置的 `gpu_batch_size=1`；单卡 batch size 32 匹配的是有效 batch，不能声称与作者的分布式执行逐位一致。

**核查层级必须如实记录：** 已验证发布元数据、压缩包内部模型路径和小型配置；尚未完整下载压缩包并自行验证 SHA-256，尚未反序列化权重，尚未实际解码数据视频，尚未取得规划或训练结果。服务端哈希不是本地下载完整性的证明。

## 4. 认真读代码后的方法理解

### 4.1 预测什么、用什么输入

`models/dino.py` 使用冻结 DINOv2 ViT-S/14 的 `x_norm_patchtokens`，保留图像 patch 特征，而不是只取整张图的单个向量。`models/visual_world_model.py` 结合视觉特征、动作嵌入和本体状态嵌入，使用 Transformer 预测后续特征。外部图像配置为 224，但该实现为配合解码器，在 DINO 编码前再缩放到 `(224 // 16) × 14 = 196` 像素，对应 14×14 个 patch；迁移涉及空间对应关系时应以实际张量尺寸为准。

PushT 的动作是二维相对位置命令。`datasets/pusht_dset.py` 默认读取 `rel_actions.pth`，先除以 100，再按固定统计量归一化；仿真执行时反归一化、乘回尺度，并通过内部 PD 控制器推动圆形执行体。它不是机械臂力矩接口。

当前配置的本体观测包含执行体二维位置和二维速度。仿真真值状态还包含被推物的位置、角度，供目标设置和评估使用；这不等于把完整仿真真值状态作为视觉模型输入。正式复现应明确记录这两条数据路径，避免把评估状态泄漏进模型输入。

`frameskip=5` 在这里不是“重复一个动作五次”：数据切片把五个连续二维动作连接为一个十维模型动作，每隔五个环境控制步取一帧。`num_hist=3` 是训练时的历史窗口长度；官方规划入口通常只给一帧当前观测，随后在模型 rollout 中逐步增加预测历史，最多取最近三帧。它并没有自动维护机械臂最近三次真实交互的上下文。`goal_H=5` 在该配置下对应 25 个环境控制步。PushT 实现的控制频率为 10 Hz，物理积分频率为 100 Hz；不能把这一配置直接搬成 Piper 的控制频率。

### 4.2 如何训练

预测器的主要损失是在特征空间比较预测与下一时刻目标，覆盖视觉和本体嵌入，排除动作维度；目标侧特征被 detach。编码器冻结。

代码同时训练图像解码器，用于重建和展示想象轨迹。解码器输入特征被 detach；当前总损失加入观测重建损失，预测图像的重建损失也被计算和记录，但不直接加入该处的总损失。因此不能把这一实现概括为“靠预测像素损失端到端训练 DINOv2”。

“从头训练一个任务”在 R4 中指从头训练该任务的预测器及相应动作/本体编码和解码模块，**仍然使用预训练、冻结的 DINOv2**，不指从随机权重训练视觉基础模型。

### 4.3 如何规划

官方 `conf/plan_pusht.yaml` 实际使用 `MPCPlanner` 包装 `CEMPlanner`。默认 CEM 参数是 300 个候选动作序列、选取损失最低的 30 个、最多 30 轮优化；候选围绕当前均值和标准差进行高斯采样，用精英样本更新分布。

默认目标是末时刻视觉特征 MSE，加上权重为 1 的本体特征 MSE。它不是单独根据渲染图像的像素距离打分，也不是调用生成式视频模型“看图评分”。

`plan.py` 会把 MPC 的规划长度和本轮执行长度都设为 `goal_H`，覆盖相应实例中的初始值。只改 `planner.n_taken_actions` 而保留这段代码，不能可靠得到想要的新控制频率；调整步长必须核实实际实例参数。

方法证据见 [视觉模型](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/models/visual_world_model.py)、[DINO 编码器](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/models/dino.py)、[PushT 数据加载](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/datasets/pusht_dset.py)、[动作切片](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/datasets/traj_dset.py)、[CEM](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/planning/cem.py)、[MPC](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/planning/mpc.py) 和 [目标函数](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/planning/objectives.py)。

## 5. 复现前一次性补齐的运行条件

R4 在工作站或 AutoDL 的 GPU 环境中执行。NX 16 GB 的部署测量属于后续任务，不能先用 NX 内存和实时延迟要求裁剪 R4 的官方模型。

| 配置项 | 执行时需要填写或核实 |
|---|---|
| `R4_ROOT` | 存放官方只读 checkout、下载文件、数据、输出的绝对目录 |
| `DATASET_DIR` | 包含 `pusht_noise` 的绝对目录，不是直接指向其 `train` 子目录 |
| `R4_CKPT_ROOT` | 包含 `outputs/pusht` 的目录；`plan.py` 会自行追加 `outputs/<model_name>` |
| Python / PyTorch / CUDA | 优先对照官方环境；若为 GPU 兼容性调整，记录原因、版本和最小差异 |
| MuJoCo 安装与动态库路径 | 官方 README 使用 MuJoCo 210；实际地址以本机为准，不照抄作者 home 路径 |
| DINOv2 缓存 | 记录 torch.hub 实际代码版本、模型权重文件和哈希，准备可访问下载源或本地缓存 |
| W&B | 可以采用本地离线记录；无需把在线账号或 API key 设为复现前提 |
| `env.num_workers` | 官方值 16；根据实际 CPU/内存确定是否保留，并记录任何修改 |
| `R4_MPC_ITERS` | 仅用于独立的有限预算协议；执行前统一冻结，并明确它改变了官方默认停止规则 |

官方 `environment.yaml` 包含 Python 3.9、PyTorch 2.3.0、torchvision 0.18.0 及 CUDA 12.1 相关包。本轮未验证它们在用户 96 GB 显卡上的可用性，不作“原环境可以直接运行”的承诺。它是运行栈参考，不是必须照搬作者 H100、Slurm 队列和 256/512 GB 内存请求的硬件规格。

普通单次 `python train.py` 的代码路径不会进入仅在 Hydra MULTIRUN 时启用的 Slurm 分布式设置。使用单次运行，不加 `-m`；保留 `plan_settings.plan_cfg_path=null`，训练完成后单独启动规划，避免自动提交作者环境下的 Slurm 作业。Hydra 的 launcher 插件依赖仍须安装。

PushT 本身使用 Pymunk，但 `env/__init__.py` 顶层导入 PointMaze，后者导入 MuJoCo/D4RL。不要据此任务是二维推动就假设可以省略所有 MuJoCo 依赖；若做懒加载等运行环境修复，保留清晰补丁。

官方 checkpoint 保存了 Python 模型对象而非单纯的 `state_dict`。升级运行栈时必须验证反序列化与类路径兼容，不能只验证 `import torch`。另，冻结的 DINOv2 不一定被放入任务 checkpoint；`torch.hub.load("facebookresearch/dinov2", ...)` 没有固定外部代码提交。仅固定 DINO-WM 的 HEAD 不足以完整固定复现依赖。

将这些核对集中成一次面向正式任务的环境与资产检查。完成后直接进入能产出结论的规划或训练，不反复增加无关 smoke test。

## 6. R4-A：官方预训练 PushT 规划

### 6.1 准备和路径

以下是未来执行模板，本次没有执行。先把绝对目录替换为实际目录；所有正式运行保留唯一 run ID，避免覆盖既有结果。

```bash
export R4_ROOT="/absolute/path/to/piper-r4"
export DATASET_DIR="$R4_ROOT/data"
export R4_CKPT_ROOT="$R4_ROOT/pretrained"
export WANDB_MODE=offline

mkdir -p "$R4_ROOT/upstream" "$R4_ROOT/downloads" "$DATASET_DIR" "$R4_CKPT_ROOT"
git clone https://github.com/gaoyuezhou/dino_wm.git "$R4_ROOT/upstream/dino_wm"
git -C "$R4_ROOT/upstream/dino_wm" checkout --detach 0a9492fa12044b852ae9e001cc74604b79c8bb0c

curl --fail --location --retry 3 \
  --output "$R4_ROOT/downloads/pusht_noise.zip" \
  'https://osf.io/download/k2d8w/?view_only=a56a296ce3b24cceaf408383a175ce28'
curl --fail --location --retry 3 \
  --output "$R4_ROOT/downloads/outputs.zip" \
  'https://osf.io/download/xvzs4/?view_only=a56a296ce3b24cceaf408383a175ce28'

sha256sum "$R4_ROOT/downloads/pusht_noise.zip" "$R4_ROOT/downloads/outputs.zip"
```

核对上文两个发布 SHA-256 后再解压。先查看归档目录，避免多套一层目录；权重归档的 `outputs/` 层本轮已经实际确认。

```bash
unzip -q "$R4_ROOT/downloads/pusht_noise.zip" -d "$DATASET_DIR"
unzip -q "$R4_ROOT/downloads/outputs.zip" -d "$R4_CKPT_ROOT"
```

数据加载器实际需要在 `pusht_noise/train` 和 `pusht_noise/val` 中找到 `states.pth`、`rel_actions.pth`、`velocities.pth`、`seq_lengths.pkl` 和 `obses/episode_XXX.mp4`；`shapes.pkl` 可选，没有时按 T 形处理。配置虽然出现 `split_ratio=0.9`，PushT loader 实际直接使用发布的 train/val 两个目录，不根据该值重新随机划分。不能把修改此值当作已完成新划分。

### 6.2 官方默认参考命令

运行环境准备好之后，在官方 checkout 执行：

```bash
cd "$R4_ROOT/upstream/dino_wm"
python plan.py --config-name plan_pusht.yaml \
  ckpt_base_path="$R4_CKPT_ROOT" \
  model_name=pusht model_epoch=latest \
  seed=99 n_evals=50 goal_source=dset goal_H=5 \
  hydra.job.chdir=true \
  hydra.run.dir="$R4_ROOT/results/pretrained_official_seed99"
```

这里显式固定输出目录与工作目录切换，因为代码会把当前目录用作输出位置。模型根目录使用绝对路径，避免 Hydra 切换目录后相对路径含义改变。

**该命令保留了作者 `max_iter=null` 的默认行为。它不是适合直接交给无人值守队列的有限预算作业，也不能仅以其最终成功率评价方法效率。** 在自动执行计划中，优先运行下一节明确标注的有限预算变体；若要复现作者默认终止协议，单独记录全部迭代、仿真调用和未结束实例，禁止把中止作业的缺失实例丢弃后只报成功案例。

### 6.3 必须分开记录的有限预算变体

在执行前统一冻结 `R4_MPC_ITERS`，命令如下。初次机制验证可以建议采用 4 轮作为起点，即每条累计主轨迹最多 100 个环境控制步，内部仿真重放另计；这是本项目建议的任务预算，不是作者的默认协议，也不是后台进程超时。后续正式比较的预算由主计划统一确定，所有方法一致。

```bash
export R4_MPC_ITERS=4
python plan.py --config-name plan_pusht.yaml \
  ckpt_base_path="$R4_CKPT_ROOT" \
  model_name=pusht model_epoch=latest \
  seed=99 n_evals=50 goal_source=dset goal_H=5 \
  planner.max_iter="$R4_MPC_ITERS" \
  hydra.job.chdir=true \
  hydra.run.dir="$R4_ROOT/results/pretrained_bounded_seed99"
```

这一变体应命名为“官方 checkpoint 的有界规划机制复现”。仅有它时，不能宣称复现了论文原始数值或全部官方协议。

此外，限制 MPC 轮数还**没有**消除下一节指出的内部仿真重置评估。要评估真正的连续执行和交互预算，需要另建 R4-C 协议；不能仅改 `max_iter` 后就改称在线适应。

## 7. 直接影响公平性的代码细节

1. **无限外层规划。** `MPCPlanner` 将 `max_iter=None` 转成 `np.inf`，循环直到所有评价实例都曾达到成功。最终成功率脱离计算量与交互量会产生误导。要报告各实例的成功轮数、总环境调用、达到任务预算仍失败的实例。

2. **CEM 内部调用真实仿真评估。** 默认 `eval_every=1`，每轮候选分布优化后，调用 evaluator 执行当前均值动作序列，并检查全部实例是否成功，从而可能提前结束 CEM。候选排序损失仍来自世界模型；不能错误地说候选直接由真值 reward 排序。但是环境成功标记确实进入了停止条件，不是完全隔离的离线记录。

3. **MPC 的反馈通过可重置仿真实现。** `PlanEvaluator.eval_actions` 调用 `env.rollout(seed, state_0, actions)`；PushT wrapper 会重置到指定状态再执行。MPC 更新观测时还会从初始状态重放累计动作。这与一条真实机械臂轨迹上每条命令只执行一次的闭环不同。所有额外 simulator rollout 应有单独调用计数；Piper 上不能照搬重放机制。

4. **指标不是常见的 PushT 最终覆盖率。** 该规划评估使用执行体与物体的联合位置差范数小于 20、角度差小于 π/9 判断成功；`state_dist` 又涉及完整状态。不要直接把这个成功率和另一个基于目标区域覆盖率的 PushT 基线拼表。

5. **目标来自验证集片段的仿真重放。** 默认 `goal_source=dset` 从验证轨迹抽取片段，重放其中动作生成初末观测。保存 `plan_targets.pkl` 才能确认不同方法使用了同一组目标；仅口头说“随机种子一样”不足以证明初始条件完全一致。若使用 `goal_source=file` 做配对比较，冻结目标文件及其哈希，并把它作为自定义配对协议记录。

这五点来自 [规划入口](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/plan.py)、[MPC](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/planning/mpc.py)、[CEM](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/planning/cem.py)、[评价器](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/planning/evaluator.py)、[PushT wrapper](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/env/pusht/pusht_wrapper.py) 和 [环境实现](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/env/pusht/pusht_env.py)。本轮没有据此改动作者实现。

## 8. R4-B：从头训练一个官方任务

选择 PushT，沿用已验证的数据路径和观测/动作定义，避免同时引入第二套环境问题。以下命令保留公开训练配置的主要超参数，关闭训练期间自动 Slurm 规划；普通单次执行使用一张实际可用 GPU。

```bash
cd "$R4_ROOT/upstream/dino_wm"
python train.py --config-name train.yaml \
  env=pusht frameskip=5 num_hist=3 num_pred=1 \
  training.seed=0 training.epochs=100 training.batch_size=32 \
  model.train_encoder=false \
  plan_settings.plan_cfg_path=null \
  ckpt_base_path="$R4_ROOT/trained" \
  hydra.job.chdir=true \
  hydra.run.dir="$R4_ROOT/trained/outputs/r4_pusht_seed0"
```

使用空的新运行目录。记录完整解析配置、实际有效 batch、实际峰值显存、训练时间、验证集特征预测误差及预测/真实轨迹对照；不将“loss 降了”作为世界模型有效性的唯一证据。

这份代码会在目录内发现 checkpoint 时自动尝试恢复，但代码核查显示：动作和本体编码器在初始化中存在无条件重新实例化路径，优化器也会重新创建，训练循环的 epochs 按本次继续增加。未经修复和验证，不能称为“精确断点续训”。首轮优先完整运行；如果中断，先定位状态恢复差异，修复单独留补丁并报告，不把自动打印的 `Resuming` 当作严格恢复证明。

模型保存位置为：

```text
$R4_ROOT/trained/outputs/r4_pusht_seed0/hydra.yaml
$R4_ROOT/trained/outputs/r4_pusht_seed0/checkpoints/model_latest.pth
$R4_ROOT/trained/outputs/r4_pusht_seed0/checkpoints/model_<epoch>.pth
```

用相同目标分布与相同规划预算评价新训练的模型：

```bash
python plan.py --config-name plan_pusht.yaml \
  ckpt_base_path="$R4_ROOT/trained" \
  model_name=r4_pusht_seed0 model_epoch=latest \
  seed=99 n_evals=50 goal_source=dset goal_H=5 \
  planner.max_iter="$R4_MPC_ITERS" \
  hydra.job.chdir=true \
  hydra.run.dir="$R4_ROOT/results/trained_bounded_seed99"
```

比较公开 checkpoint 和自训练模型时，先锁定相同任务、数据、动作归一化、规划目标、步数预算和目标实例，再比较成功率、达到成功所需步数、特征预测误差和规划用时。公开 checkpoint 与本次训练的差异不应立即被解释成方法优劣；需要先核查发布模型 epoch、运行栈、分布式有效 batch 和检查点选择差异。

训练代码与配置来源：[train.py](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/train.py)、[conf/train.yaml](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/conf/train.yaml)、[conf/env/pusht.yaml](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/conf/env/pusht.yaml)、[官方 PushT 规划配置](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/conf/plan_pusht.yaml)、[环境依赖](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/environment.yaml)。

## 9. R4 的合格交付与后续研究连接

完成 R4-A 和 R4-B 后至少交付：

- 代码、数据归档、模型及外部 DINOv2 的版本/哈希清单，和任何运行环境补丁。
- 一份方法卡：输入、动作语义、预测量、训练损失、规划目标、评价真值分别是什么。
- 预训练与自训练模型的可复跑命令、解析配置、日志、固定目标文件、视频和失败样例。
- 官方默认协议与有界变体分列的结果卡；报告未完成或失败情况，不能仅保留成功视频。
- 至少一项连接主线的实证诊断：在固定模型与规划预算下，对比特征预测误差和实际动作后果，判断“模型看起来预测合理”是否能转化为更好的动作选择。它属于诊断，不预设某种创新成立。

随后才进入 R4-C（本项目研究协议）：建立每步只执行一次、候选动作只在模型中计算、具有统一任务交互预算的连续闭环，保证评价真值只用于评价；区分历史上下文更新、隐状态估计和参数更新；再引入训练未覆盖的物理条件。若候选算法使用额外探测交互，把这部分计入预算，与同预算强历史策略和普通闭环世界模型公平比较。

Piper 迁移必须另建任务定义与数据接口：腕部相机运动和遮挡、RGB-D 标定和失效、三维末端/关节命令、命令与实际执行时间对齐、物体结果的独立评价都要重新验证。R4 只证明研究者理解并掌握了一个可用的视觉世界模型基线。**能否在未知条件下通过历史估计和预测真正改善连续操作，仍然是主计划需要证伪或支持的研究问题。**
