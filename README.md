# Piper H：未知物理条件下的快速自适应视觉操作

本仓库从**官方方法复现、公开数据和可控仿真实验**开始，逐步研究模型如何帮助单腕视觉机械臂在未知物理条件下改善操作。目标期刊为 IEEE Transactions on Robotics（T-RO）；是否具有相应贡献强度，由方法比较和实验决定。

## 项目目标

以 Piper H、官方平行夹爪和腕部 RGB-D 相机为主要实机平台，研究机器人如何利用有限示范与交互历史，形成对执行响应和物体交互的有效判断，预测候选命令的后果，并在未知物理条件下更快改善连续操作。

长期保留 VLA、世界模型、可微动力学与控制协同的路线。当前不预先规定最终必须包含哪些网络；执行器预测、单次抓放和推物都是研究入口，最终评价关注适应效率、闭环任务表现、跨条件与跨任务迁移。

**第一轮已在 D54 开展实际训练与仿真。** OMX 按未知负载留出的因果研究轨已完成，其他阶段的实际进展、结果和产物见[第一轮报告](reports/ROUND_01_REPORT.md)与[运行状态](reports/STATUS.md)。

## 从这里开始

1. 阅读 [研究目标与假设](docs/RESEARCH_GOAL.md)，保持研究范围准确。
2. 阅读 [完整路线](docs/ROADMAP.md) 和 [第一轮执行计划](docs/FIRST_ROUND.md)。
3. 将 [Codex 启动提示词](prompts/CODEX_START.md) 交给实际训练环境中的 Codex 执行。
4. 续接任务使用 [继续执行提示词](prompts/CODEX_CONTINUE.md)，以仓库状态、进程、日志和检查点为准。

## 首轮安排

| 编号 | 工作 | 首轮要求的证据 |
|---|---|---|
| P0 | 环境、版本、数据和运行事实登记 | 可追溯的源版本、数据清单与一次代表性工作负载测量 |
| R1 | NeuralActuator 官方 OMX 复现 | 真正训练、官方指标评估、检查点和协议差异记录 |
| R2 | ManiSkill 名义任务与 Diffusion Policy | 从初态执行的完整仿真回合、成功与失败视频、逐回合结果 |
| R3 | DROID 官方数据管线与单腕观测适配 | 时间与动作语义核对；公开真实数据上的小规模学习/评估结果 |
| E1 | 物理变化与信息有效性实验 | 相同动作在不同条件下的响应、可观察性与可改进行为空间 |

R1、R2 和 R3 可分工推进；实际 GPU 并发由峰值显存、主存和吞吐决定。首轮没有后台强制结束时间，但每个实验有明确训练步数、数据规模和评价协议。满足首轮范围后提交结果，不把安装成功当成复现完成。

## 后续阶段

R4 复现视觉世界模型与规划；E2 检验历史适应、统一模型和结构化模型；E3 检验模型与策略共同设计及 VLA 接入；E4 扩展任务与泛化；H1 开展 Piper 实机迁移；H2 测试 NX 部署。完整含义、进入条件和退出产物见 [路线](docs/ROADMAP.md)。

## 必须分开的三类结果

- `official_reproduction`：保留官方环境、输入、控制器、数据划分和评测定义，记录发现的问题。
- `research_protocol`：使用经过核对的因果输入、独立划分、统一控制接口和明确适应预算。
- `hardware_transfer`：在 Piper 上验证新的本体、相机和控制接口下的行为。

三类结果分别报告；改变相机、动作空间、回合时限或任务后，不直接与原论文数字并列排名。

## 文档导航

| 文档 | 内容 |
|---|---|
| [研究目标](docs/RESEARCH_GOAL.md) | 科学问题、候选假设、成功和否定证据 |
| [完整路线](docs/ROADMAP.md) | 阶段、依赖、每个代号的含义 |
| [第一轮](docs/FIRST_ROUND.md) | 立即执行的工作、并行顺序、验收与故障分流 |
| [复现规则](docs/REPRODUCTION_PROTOCOL.md) | 官方行为、兼容补丁、自定协议的区分 |
| [实验协议](docs/EXPERIMENT_PROTOCOL.md) | 因果性、可辨识性、划分、公平基线与统计 |
| [数据计划](docs/DATA_PLAN.md) | NAD、DROID、ManiSkill、FMB 的职责与字段合同 |
| [候选数学表述](docs/MODEL_FORMULATION.md) | 观测、历史、耦合动力学、更新与控制目标 |
| [运行与资源](docs/RESOURCE_AND_RUNBOOK.md) | 环境隔离、并行、tmux、产物与 GitHub 记录 |
| [上游来源](docs/UPSTREAM_SOURCES.md) | 官方代码、固定提交、论文和文档 |
| [NeuralActuator 核对](docs/reproduction/NEURALACTUATOR.md) | 真实命令、入口、配置、验证与时间对齐问题 |
| [ManiSkill 核对](docs/reproduction/MANISKILL.md) | PPO/DP 接口差异、完整闭环和物理信号 |
| [DROID 核对](docs/reproduction/DROID.md) | 官方外部相机配置、动作转换、单腕变体 |
| [DINO-WM 核对](docs/reproduction/DINO_WM.md) | 后续视觉世界模型与规划复现 |
| [36 项数据资源](references/DATASET_CATALOG.md) | 前轮审查结论与官方入口 |
| [机器可读数据审查](data_manifests/public_dataset_audit_20261203.json) | 前轮样本级审计及核验边界 |

## 当前不作为启动依赖的事项

前期使用公开真实数据与新生成仿真交互；新增 Piper 示范不是开始条件。已有 Piper 演示可在复核后接入，但不能把下一帧状态标签直接当成真实命令。NX 部署在核心方法稳定后独立评价。

本仓库保持独立，不修改旧 π、腿臂、MCP-RL 或其他项目的代码与运行进程。只在本项目中保存新的复现、实现和证据。

