# Piper 研究仓库的 ManiSkill 首轮复现与实验计划

核查日期：2026-12-03。面向 `kaiwen123-yang/piper-arm-test`；设备前提为 Piper H、平行夹爪、腕部相机、96 GB 显存工作站与 16 GB Orin NX。

**建议先复现官方 Diffusion Policy 的单臂视觉动作策略，获得从正常初态出发的完整闭环结果；随后验证物理条件改变是否产生可观测、可利用的动作后果；最后才比较统一 latent 与结构化模型。** PPO 作为官方名义任务验证和后续仿真数据生成参考。现阶段不需要真实采集，也不需要先写大型 world model 框架。

本文完成的是官方文档、源码、命令参数和实验设计核查，**没有安装运行 ManiSkill、训练模型、操纵机械臂或修改远程仓库**。下列命令是经过官方源码核对的待运行入口，不代表已经在本机跑通。

## 1. 固定来源与首个任务

通过 `git ls-remote` 查询到官方 `main` 的提交为 **`62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3`**，随后按该 SHA 重新下载并核对了 PPO、DP、PushCube、Panda、下载与回放源码。12 个此前从 `main` 阅读的文件与固定提交逐字一致；再补读 DP 的评测与建环境代码。来源哈希保存在随附的 `../../references/maniskill_source_manifest.json`。后续复现应固定这个提交和实际安装依赖版本，不把会变化的 `latest/main` 当作实验版本。[S1–S9]

| 项目 | 首轮选择 | 理由与边界 |
|---|---|---|
| 任务 | `PushCube-v1` | 官方有单臂环境、公开演示、PPO 和 DP 训练入口；任务简单，适合先检查完整流程。[S1][S3][S5] |
| 机器人 | 默认 `panda` | 7 轴机械臂、平行夹爪，官方该任务明确支持；先验证方法。它与 6 轴 Piper H 的运动学、执行器和相机分布不同。[S5][S6] |
| 主策略 | 官方 DP 的 RGB 版本 | `train_rgbd.py --obs-mode rgb` 是官方 PushCube 基线配置。文件名虽为 RGBD，不能因此声称 RGBD 已经过同等测试。[S2][S3] |
| 主研究动作接口 | `pd_ee_delta_pos` | Panda 下为末端三维平移增量加夹爪，共 4 维；实际下发的是控制器输入，经过 IK 与 PD 执行，不是直接力矩。[S6] |
| 主要基线时限 | 100 个控制步 | 官方 PushCube DP 脚本显式设置为 100；后续比较模型统一这个时限。[S3] |
| 观察 | 先 RGB 主基线；state 用于排错与物理诊断 | `state` 包含物体位姿等特权信息，不能把 state 结果当成腕部视觉实机结果。[S5] |
| 相机 | 官方固定视角，128×128 | 先复现已提供的视觉配置；成功后再加腕部相机测试。任务默认并不是 Piper 腕部视角。[S5] |
| 仿真后端 | DP 原样复现使用 `physx_cpu` | 保持与官方 motion-planning 演示处理和评测配置一致。CPU 物理不意味着视觉训练不使用 GPU。[S2–S4] |

暂不把 `PushT-v1` 当作“相同平行夹爪平台的直接替代”：它的标准配置使用 `panda_stick`。第二个任务可以在首轮结果后从平行夹爪支持的推拉、抓持或工具任务中选择，以接触模式和物理信号是否充分为准，而不是追求任务数量。

### 不能混在一张排名表中的两个官方配置

当前 PPO `ppo.py` 默认 `control_mode="pd_joint_delta_pos"`，Panda 下为 7 个关节增量加夹爪；`PushCube-v1` 默认时限是 50 步。DP 官方脚本显式用 4 维 `pd_ee_delta_pos` 和 100 步。PPO 还使用 state 观察和 GPU 物理，DP 主配置使用 RGB 与 CPU 物理。[S1][S3][S5][S6]

因此，**原样复现的 PPO 与 DP 用来验证各自流程，不能直接据其成功率排名。** 后续若需要 PPO 对照，要重新统一观察、动作、时限、重置分布、后端与评价协议；改变后的命令属于我们基于官方实现的实验配置，应重新确认名义表现。

## 2. 官方代码真实提供了什么

| 对象 | 当前核实情况 | 在本项目中的角色 |
|---|---|---|
| PPO | 官方 README、单文件实现、训练与 checkpoint 评测命令齐全。[S1] | 环境/奖励/闭环检查；之后可生成有策略覆盖的仿真轨迹。 |
| Diffusion Policy | 官方 state 与视觉训练代码、PushCube 配置、训练中闭环评测函数齐全。[S2–S4][S8] | **视觉动作策略主基线**，第一轮必须真正训练至少一个版本并从初态闭环评测。 |
| Standard BC | 官方当前 baseline 页面仍标 WIP。[S10] | 不编造“官方 MLP-BC 命令”；若以后实现小 MLP，则明确为本项目基线。 |
| ACT | 官方页面给出代码入口。[S10] | 可作为后续不同策略范式的对照，不与首轮 DP 一起铺开。 |
| TD-MPC2 / 官方 world model | 当前官方 RL baseline 页面 TD-MPC2 仍标 WIP；本轮没有核实到可直接承诺复现的官方 action-conditioned world model 入口。[S11] | 后续简单前向模型、历史模型、latent 模型均应标为本项目实现，或另行审计独立论文代码。 |

第一轮的“完成”应是模型权重、训练日志、统一记录的闭环指标和完整录像，而不只是下载了 checkpoint、成功回放一段专家演示或训练 loss 下降。

## 3. 已核对的操作入口

运行前先按官方安装说明确认 CUDA、渲染与依赖能共存，记录 GPU 型号、驱动、PyTorch/CUDA、SAPIEN、ManiSkill SHA、Python 和包版本。官方不同基线的示例环境可能较旧，不能未经实测就承诺对当前显卡架构兼容。[S12]

### 3.1 下载公开数据：它不是我们新采集的仿真轨迹

官方模块中明确注册了 `PushCube-v1`，其数据来源是 Hugging Face 的 `haosulab/ManiSkill_Demonstrations`。默认原始演示保存状态、动作和 reset 参数，视觉观察通常通过回放生成。[S7]

```bash
python -m mani_skill.utils.download_demo "PushCube-v1"
```

下载后先核对 HDF5 与同名 JSON：来源类型、控制模式、后端、动作维度、轨迹数、长度分布、成功过滤、数据生成版本。公开文件中的 motion-planning 与 RL 演示不可只因为任务 ID 一样就互换。

以下是依据官方脚本与回放 CLI 缩小的单条验证命令；它从记录初态出发执行动作，先核对渲染、动作转换和完整专家行为，不生成覆盖训练集的文件：[S4][S7]

```bash
python -m mani_skill.trajectory.replay_trajectory \
  --traj-path "${HOME}/.maniskill/demos/PushCube-v1/motionplanning/trajectory.h5" \
  --use-first-env-state -c pd_ee_delta_pos -o rgb \
  --save-video --count 1 --num-envs 1 -b physx_cpu
```

确认单条后，可依据同一官方入口生成 RGB 训练观察，例如先处理 100 条：[S4][S7]

```bash
python -m mani_skill.trajectory.replay_trajectory \
  --traj-path "${HOME}/.maniskill/demos/PushCube-v1/motionplanning/trajectory.h5" \
  --use-first-env-state -c pd_ee_delta_pos -o rgb \
  --save-traj --count 100 --num-envs 10 -b physx_cpu
```

`--count 100` 是请求处理数量，不能先验认定最终有 100 条可训练轨迹。动作转换、成功过滤和回放差异可能影响输出，必须读结果 JSON 并报告处理/保留/失败数量。CPU 并发 10 仅沿用官方脚本，可按实测 CPU、渲染与内存资源调整。

这里生成的新 RGB 是**公开演示的派生观察/控制转换数据**。它不是物理随机化数据，也不是策略在线交互带来的新失败样本。

### 3.2 主基线：官方 DP 的 RGB PushCube 配置

工作目录：固定提交的 `ManiSkill/examples/baselines/diffusion_policy`。先根据该目录 README/setup 安装基线依赖。以下命令由官方 `baselines.sh` 的 PushCube RGB 配置展开，显式写出 seed，取消外部 W&B 上传，其他主要设置保持一致；参数均在该版本源码中存在。[S2–S4]

```bash
python train_rgbd.py --env-id PushCube-v1 \
  --demo-path "${HOME}/.maniskill/demos/PushCube-v1/motionplanning/trajectory.rgb.pd_ee_delta_pos.physx_cpu.h5" \
  --control-mode pd_ee_delta_pos --sim-backend physx_cpu \
  --num-demos 100 --max_episode_steps 100 \
  --total_iters 30000 --obs-mode rgb \
  --seed 1 --exp-name dp_pushcube_nominal_rgb_s1 \
  --demo_type motionplanning
```

如果回放输出不足 100 条，先查原因再确定实际样本量；不要让命令中的样本数代替对数据的核实。减少 batch、迭代数或改网络属于资源试跑配置，应记录差异，不能宣称复现了原配方。

源码默认 `capture_video=True`，训练每隔若干迭代调用官方 `evaluate`，评测从 `env.reset()` 开始，按完整时限记录 `success_once`、`success_at_end` 等指标，并保存最佳 checkpoint。**没有核实到该训练脚本的独立 `--evaluate` CLI，不能照搬 PPO 的评测参数。**[S8]

有两个必须补齐的实验记录细节：官方 CPU 多环境评测仅给第一个环境录像，`RecordEpisode` 设置 `save_trajectory=False`；其空间 seed 也不能代替显式的逐 episode 环境初态清单。因此，主仓库需做一个很薄的评测适配层，复用官方模型和动作执行逻辑，显式指定评测初态/seed，保存逐 episode 轨迹与成功、失败录像。这是新增工作，不是声称官方命令已经完成。[S8]

### 3.3 可选基础检查：PPO 原样名义任务

工作目录：固定提交的 `ManiSkill/examples/baselines/ppo`。以下训练命令直接来自官方 README；它会真正进行 RL 训练，不能与“仅回放演示”混称。[S1]

```bash
python ppo.py --env_id="PushCube-v1" \
  --num_envs=2048 --update_epochs=8 --num_minibatches=32 \
  --total_timesteps=2_000_000 --eval_freq=10 --num-steps=20
```

`2048` 是官方配置，不是对本机资源的保证。先短程资源试跑，再决定是否保留；改环境数会影响 PPO 每批样本数，应如实记录。当前 `ppo.py` 使用 GPU 物理，不存在已经核实的通用 `--sim-backend` 运行开关。

训练成功后，用实际产生的 checkpoint 路径替换下述占位路径。源码通常写到 `runs/<run_name>/final_ckpt.pt` 或迭代 checkpoint。[S1]

```bash
python ppo.py --env_id="PushCube-v1" \
  --evaluate --checkpoint=path/to/model.pt \
  --num_eval_envs=1 --num-eval-steps=1000
```

官方评测会保存视频与轨迹。1000 个评测步可以包含多段 episode；归档时按 episode 区分。先用单环境便于逐条检查，再扩大并行。

> 与主计划的执行顺序统一：PPO是可选参考，不是DP的启动门槛。E1提前附加腕相机记录和可观测性诊断（不改官方策略输入、不要求先训练腕策略），分别记录E1-physics和E1-wrist；下文阶段D指完整腕策略训练/迁移，不能据固定相机或state结果提前宣称部署观察已验证。结构化收益分析前纳入静态分模块组合对照。

## 4. 四个连续实验阶段及进入下一步的依据

### 阶段 A：把名义任务真正做通

首轮优先完成一次 DP RGB 实际训练，并在未参与训练数据选择的正常初态上运行完整闭环。先审查少量完整样本，再进行至少 100 个预先固定初态的名义评测；扩展研究时增加独立训练种子。100 是初步诊断规模，不能自动等同于最终论文的统计充分性。

保存从 reset 到终止/超时的全部轨迹，不能从“已经接触方块”的中间状态开始冒充完整完成任务。录像至少包括预先指定 episode、首个成功、各类失败；指标统计包含所有 episode。失败不只记录 boolean，区分没有到达物体、接触后无推进、推出目标、掉落/翻转、观察或控制异常。

本阶段只回答：官方视觉动作策略能否在我们固定的软件环境和任务配置上可靠执行。若名义任务本身未通，先解决数据转换、图像预处理、动作尺度、控制模式、时限、版本与后端差异，不把这些工程失败解释为“未知物理适应不足”。

### 阶段 B：先证明物理信号存在，再扩展网络

PushCube 源码的方块边长为 4 cm，成功区域半径为 **0.1 m**；目标中心在初始方块前方约 0.2 m。Panda 默认 arm PD 参数为 stiffness **1000**、damping **100**、force limit **100**。较宽容的成功条件与较硬的执行控制可能遮掩质量/摩擦变化。[S5][S6]

因此，成功率不下降并不能说明“物理相同”，下降也不能直接说明“已有可适应信号”。先做下面的成对干预：

1. **执行侧实验**：在无物体接触的正常工作空间中，使用相同初态和同一组平滑、有不同频率/幅度的动作序列，分别改变可控的驱动阻尼/增益或显式动作延迟。记录目标/实际关节、TCP、执行相位差和跟踪误差。没有速度或时间变化的序列不适合识别时延。
2. **接触侧实验**：保持外观、相机、初态和控制器一致，单独改变物体质量、接触摩擦；执行同一段接近—接触—推动—停止序列。比较物体位姿/速度、滑移、停下距离和动作后多步轨迹。持续缓慢推物时质量效应可能很弱，不能默认视觉里能辨认质量。
3. **组合实验**：在前两项有信号后，再组合执行误差和物体物理条件，检验它们是否会导致相似表面结果、不同补偿动作。这才是比较统一 latent 与结构化表示的合理依据。

第一轮只设名义值和温和变化，先读出仿真中的实际物理值，不能从未显式设置物理参数的任务代码中猜质量/摩擦。干预范围应有物理意义；若需要把质量或控制增益改到明显不合理才产生差异，应承认当前任务不适合支撑该研究假设，转向更有动态/接触区分度的任务。

官方支持在加载时设置质量、摩擦等属性，支持控制器 joint drive 的变更；GPU 物理初始化后有些物体属性不能直接改，需要重建环境。每个并行环境的独立摩擦随机化还需分别构建物体/材质，避免共享材质导致所有环境一起变化。时延队列与统一配置记录需要我们补充；先别把回合内突变当成已具备的标准能力。[S13]

必须同时报告以下诊断，而非只看成功率：

| 诊断 | 测什么 | 怎样解释 |
|---|---|---|
| 连续位移与轨迹差异 | 相同动作在不同条件下的物体位移、速度、停止距离、短/多步轨迹误差 | 与同条件重复运行的波动对比，确认物理干预真的改变动作后果。 |
| 执行误差 | 目标和实际关节/TCP 的跟踪误差、延迟、饱和 | 判断问题来自执行侧还是接触侧；没有观测到的变量不能假装是可用输入。 |
| 任务误差 | 最终目标距离、越界、接触持续性；同时保留官方成功定义 | 避免 0.1 m 成功容差掩盖差别。新增连续指标不等于偷偷修改原基准。 |
| 可预测性 | 历史能否改善在独立初态/物理条件上的动作后果预测 | 诊断信号是否能由将来实际可用的观察推断，不能只用仿真真值证明可辨识。 |
| oracle 改善空间 | 同预算下，使用已知物理/执行条件的条件化策略或规划器能否改善结果 | 若 oracle 也没有改善，可能是任务已饱和、动作集合不合适或规划器无效，不宜直接增加适应网络。 |

oracle 要有明确实现与公平预算：已知条件的模型预测、条件化策略或有限动作候选评估均可作为不同上界诊断，但不能把任一简陋 oracle 失败解释成“物理适应理论上无用”。必须从同样正常初态开始，计算额外计算/探测成本。

**重要：** `--use-env-states` 会每步强制恢复记录状态，适合复原视频，不能用于证明新物理条件下的自然动力学响应。成对物理实验只恢复初始状态，然后真实 `step(action)`。此外，状态恢复不能代替保存物理、控制器、相机和延迟队列配置。

### 阶段 C：建立小而有区分度的算法对照

仅在阶段 B 显示“有影响、可观测、有改善空间”后建立以下对照。模型先用 state/低维观测检查假设，再推进到 RGB 与将来的腕部输入；两种阶段的结论分开。

| 对照 | 目的 |
|---|---|
| 当前观察 + 动作的前向模型 | 检验无历史、无适应的下界；先确定预测目标和时间对齐正确。 |
| 历史拼接/循环模型 | 排除改进仅来自增加历史信息。 |
| 统一 latent 模型 | 从历史推断一个条件表示，统一解释执行与物体响应；这是必须认真调参的强对照。 |
| 结构化模型 | 分别建模命令到实际执行、执行到物体响应，再决定是否共享/交换潜变量；其优势是待验证假设。 |
| 条件真值 oracle | 量化条件可知时的上界和残余误差，防止将感知、识别、模型误差混为一谈。 |

公平性至少控制：训练/交互总量、观察历史长度、动作接口、时限、模型容量或容量曲线、优化预算、候选动作数量和在线计算预算。结构化方法不能额外拿到物理真值或接触标签而统一 latent 没有，也不能把 state 模型对 RGB 模型的优势称为结构化优势。

还要固定动作块与反馈频率：当前 DP RGB 默认观察历史为 2 步、预测 16 步、连续执行其中 8 步后重新推断。[S3][S8] 如果一种方法每控制步更新、另一种仍每 8 步更新，改进可能来自更频繁反馈。研究阶段可以单独比较执行块长度，但不能把它与表示结构同时改动却只归功于 latent；同样要计算增加的推断时间。

先评估一步与多步预测、候选动作结果排序，再评估将模型用于选动作后的闭环收益。只把模型接到 DP 的动作生成后面但从不影响控制，最多说明预测能力，不能声称在线适应提高任务完成率。

数据按完整 episode、初态和物理条件划分，不能随机切帧。优先考察“各因素单独在训练中出现，但组合在测试中未出现”，之后才扩展范围外条件。每个测试 episode 从同一先验开始适应；记录允许使用的历史、探测步数和是否跨 episode 保留状态。训练/验证/测试的条件与初态列表提前保存。

如果统一 latent 已能解决问题，或结构化模型只在极少数人为条件胜出，应按证据修正方向。T-RO 研究贡献需要普遍机制、充分对照和后续实机验证，而不只是将两个网络模块拼接。

### 阶段 D：再扩展到腕部观察、第二任务与 Piper

先保持动力学和任务不变替换/增加腕部相机，确认遮挡、尺度、视角运动不会使前面验证的信号消失。然后选择第二种不同接触机制的任务，检查结论是否仅适用于推方块。最后再建立 Piper 动作适配、实际频率/时延测量和小规模实机验证。

96 GB GPU 用于训练与仿真；Orin NX 的首要问题是固定 batch=1、视觉编码加历史推断加策略输出的实测延迟、峰值内存和控制周期。不要用桌面 GPU 的吞吐量替代部署可行性，也不必在首轮物理假设尚未验证时先做量化和部署优化。

## 5. 数据 provenance：至少区分三类

| 类别 | 来源 | 能回答什么 |
|---|---|---|
| 原始公开演示 | 官方下载的 HDF5/JSON | 名义技能学习、格式与时间对齐验证。 |
| 公开演示派生数据 | 在固定版本中回放、生成 RGB/转换动作 | 复现官方视觉策略；需记录转换过滤和输出变化。 |
| 本项目新增仿真交互 | DP/PPO/探测策略在受控物理条件下真实运行 | 新失败、物理敏感性、未知组合、闭环适应。它无需真实采集，但不能称为“公开数据原本已经有”。 |

新增轨迹至少保存：episode ID、seed/初态、任务/机器人/仿真版本、控制和仿真频率、原始命令及归一化规则、延迟后实际送入控制器的动作、可获得的目标与测量状态、传感器时间、任务指标、成功/失败、完整物理配置。物理真值用于诊断与 oracle，默认不作为待部署策略的输入。

收集失败时不能只保留成功轨迹或事后仅截取“效果明显”的时段。固定数量与固定条件的采集清单应包含全部结果。后续加入探索策略时，另标来源和动作分布，避免把 on-policy 与 off-policy 的差异错误归因于模型结构。

## 6. 与 NAD / DROID 并行，但不争抢资源

可并行的工作是 NAD 的执行命令—响应时间对齐审计、DROID 的视觉/动作字段与相机样本审计、论文复现说明，以及 ManiSkill 的环境安装/小规模回放。它们在研究上提供执行侧和真实视觉分布参考，但不能直接填补“同一初态、相同动作、可控物理参数”的反事实评测。

GPU 任务建议先串行跑通一个完整训练/评测周期，测出实际峰值显存、GPU 利用率、仿真步速、图像解码与磁盘吞吐，再决定并发。DP 源码中部分数据流程会将样本预载入 GPU，RGB 数据规模和评测渲染还会带来额外占用；只看模型参数量会低估资源。

初始可以让 CPU 数据审计和下载与单个 GPU 训练共存；只有测到稳定余量时才开启第二个 GPU 作业。并发前后检查单位时间吞吐和评测时峰值，避免总吞吐反而下降。每个作业使用独立输出目录、随机种子和资源记录，避免共用默认 `runs/` 名称或覆盖转换数据。不要把“尽量占满 96 GB”当作实验目标。

## 7. 新仓库首批产物与完成标准

建议只建立满足首轮的少量产物，暂不搭通用训练平台：

- `docs/maniskill_reproduction.md`：固定版本、依赖、官方/改动配置和已实测命令。
- `configs/`：名义 DP、PPO 参考、物理干预与评测初态清单；不同配置用不同任务/实验标识，保留官方 `PushCube-v1` 含义。
- `manifests/`：原始数据校验、回放输出、来源与完整条件；不提交大规模原始视频和权重。
- 一个薄的评测/记录入口：加载真实训练得到的策略，从明确初态运行，保存成功与失败，以及连续任务/执行误差。
- `reports/first_nominal_run.md`：一次实际训练与完整评测的结论、录像索引、失败分类、资源占用和下一步物理探测选择。

进入算法创新阶段之前，应能拿出三组具体证据：**名义策略真的完成任务；参数干预真的改变动作后果；这些差异可从允许的观察历史判断，且知道条件时存在控制改善空间。** 任何一组缺失，都先解决对应问题，不用扩大模型或更多任务掩盖。

## 官方来源

以下源码链接均固定到本次核查 SHA；在线文档用于说明当前功能状态，实验版本仍以源码为准。

- [S1] PPO README 与实现：[README](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/examples/baselines/ppo/README.md)，[ppo.py](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/examples/baselines/ppo/ppo.py)。
- [S2] DP [README](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/examples/baselines/diffusion_policy/README.md)。
- [S3] DP [baselines.sh](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/examples/baselines/diffusion_policy/baselines.sh)，[train_rgbd.py](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/examples/baselines/diffusion_policy/train_rgbd.py)，[train.py](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/examples/baselines/diffusion_policy/train.py)。
- [S4] 官方 [replay_for_il_baselines.sh](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/scripts/data_generation/replay_for_il_baselines.sh)。该文件部分 RGB 示例的路径连接存在缺少 `/` 的情况，本文命令采用实际正确路径，不能直接整文件盲跑。
- [S5] [PushCube 任务源码](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/tasks/tabletop/push_cube.py)。
- [S6] [Panda 机器人及控制器配置](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/agents/robots/panda/panda.py)。
- [S7] [download_demo.py](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/utils/download_demo.py)，[replay_trajectory.py](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/trajectory/replay_trajectory.py)。
- [S8] DP [evaluate.py](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/examples/baselines/diffusion_policy/diffusion_policy/evaluate.py)，[make_env.py](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/examples/baselines/diffusion_policy/diffusion_policy/make_env.py)。
- [S9] [官方仓库固定提交](https://github.com/mani-skill/ManiSkill/tree/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3)。
- [S10] [Learning from Demonstrations — Baselines](https://maniskill.readthedocs.io/en/latest/user_guide/learning_from_demos/baselines.html)。
- [S11] [Reinforcement Learning — Baselines](https://maniskill.readthedocs.io/en/latest/user_guide/reinforcement_learning/baselines.html)。
- [S12] [Installation](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html)，[Learning from Demonstrations — Setup](https://maniskill.readthedocs.io/en/latest/user_guide/learning_from_demos/setup.html)。
- [S13] [Domain Randomization](https://maniskill.readthedocs.io/en/latest/user_guide/tutorials/domain_randomization.html)。
