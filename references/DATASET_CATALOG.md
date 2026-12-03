# 前轮公开数据资源目录

核验截止2026-12-03。共36项相关资源，含版本、聚合入口、工具、环境和未开放近邻；不是36套独立可直接训练的数据。完整字段和实际样本审查见[审计JSON](../data_manifests/public_dataset_audit_20261203.json)。

当前首选NAD、DROID raw和ManiSkill；FMB作为接触扩展。原始审查属于前轮工作，当前执行需固定实际数据版本。

## 01　Neural Actuation Dataset

- 记录ID：`NAD`
- 使用定位：A：执行侧首选，但清洗重划分后使用
- 年份：2026 RSS
- 核验深度：完整官方数据卡、GitHub数据说明、5个CSV实查、完整485CSV metadata清单；论文方法在前轮已读，本轮重点核实公开数据。

官方入口：
- <https://huggingface.co/datasets/frankzydou/NAD/blob/main/README.md>
- <https://raw.githubusercontent.com/Frank-ZY-Dou/Dynamics-Modeling/main/NeuralActuator/docs/dataset.md>
- <https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/main/NeuralActuator/README.md>
- <https://roboticsproceedings.org/rss22/p159.html>

## 02　DROID（优先 raw，而非仅标准 RLDS）

- 记录ID：`droid_raw`
- 使用定位：A：第一阶段真实数据主线
- 年份：2024
- 核验深度：论文正文与数据采集方法 + 官方 schema + collector/IK 源码 + Google Cloud 实际对象列表 + 一个 raw 失败轨迹载荷
- 研究关系：先从单臂接触任务子集建立 command→实际末端/关节响应、末端轨迹+视觉→物体交互后果两个模块，比较独立 latent 和混合 latent；用前缀在线更新、后缀预测评估。视觉+proprio 的 student 可用 raw torque 做训练期辅助监督，部署时不假设 Piper 有同等力觉。
- 边界：["7-DoF Franka 到 6-DoF Piper 是跨平台迁移，不可直接复用 joint action。", "官方默认7维 action 的注释存在6x joint velocity表述不一致，优先显式 action_dict 并核对 collector。", "离线轨迹不能验证新主动探测动作的反事实效果。", "原始路径和文件 metadata 包含采集人员信息；下游报告只需任务、机器人和场景标识，不传播个人字段。"]

官方入口：
- <https://droid-dataset.github.io/droid/the-droid-dataset>
- <https://arxiv.org/pdf/2403.12945>
- <https://github.com/droid-dataset/droid/blob/main/droid/franka/robot.py>
- <https://github.com/droid-dataset/droid/blob/main/droid/robot_ik/robot_ik_solver.py>
- <https://github.com/droid-dataset/droid/blob/main/droid/misc/time.py>
- <https://github.com/facebookresearch/fairo/blob/main/polymetis/polymetis/protos/polymetis.proto>

## 03　ManiSkill3 / ManiSkill Demonstrations

- 记录ID：`S01`
- 使用定位：首选构建/闭环验证平台
- 年份：2024–2026; RSS 2025 platform
- 核验深度：已读官方demo schema、controller、domain randomization、replay/RNG文档；下载并解析10.5MB PushCube HDF5与PushCube/PushT JSON；未安装运行模拟器。
- 研究关系：现成demo初始化DP与前向模型；新算法在已知ground truth但测试隐藏的物理组合下交互评估。使用模拟器生成新数据≠纯消费已有公开数据，但仍无需自采真实机器人数据。

官方入口：
- <https://maniskill.readthedocs.io/en/latest/user_guide/datasets/demos.html>
- <https://maniskill.readthedocs.io/en/latest/user_guide/tutorials/domain_randomization.html>
- <https://maniskill.readthedocs.io/en/latest/user_guide/concepts/controllers.html>
- <https://maniskill.readthedocs.io/en/latest/user_guide/concepts/rng.html>
- <https://maniskill.readthedocs.io/en/latest/user_guide/datasets/replay.html>
- <https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations>
- <https://maniskill.readthedocs.io/en/latest/robots/index.html>
- <https://github.com/mani-skill/ManiSkill/blob/main/mani_skill/envs/tasks/tabletop/push_t.py>
- <https://github.com/mani-skill/ManiSkill/blob/main/mani_skill/envs/tasks/tabletop/push_cube.py>
- <https://github.com/mani-skill/ManiSkill/blob/main/mani_skill/envs/tasks/tabletop/pull_cube_tool.py>

## 04　Functional Manipulation Benchmark

- 记录ID：`FMB`
- 使用定位：A：视觉接触交互主数据候选
- 年份：2024在线发表；IJRR 44(4)为2025卷期。
- 核验深度：原论文§3.5–3.7/§5关键实验+官方逐字段schema
- 边界：10Hz高层数据不适合精细电机辨识；必须避免将同一完整轨迹各primitive随机放入不同split；F/T不可直接当Piper可用部署模态；对象几何变化≠受控隐藏物理变化。

官方入口：
- <https://functional-manipulation-benchmark.github.io/dataset/>
- <https://arxiv.org/html/2401.08553v3>
- <https://functional-manipulation-benchmark.github.io/procedure/index.html>
- <https://journals.sagepub.com/doi/10.1177/02783649241276017>

## 05　REASSEMBLE

- 记录ID：`REASSEMBLE`
- 使用定位：B：真实接触/失败状态建模，不作command-response主数据
- 年份：2025 RSS
- 核验深度：论文§III–V/appendixB、官方schema、实际转换脚本审查
- 边界：官方RLDS示例仅保留成功片段，且不保留F/T；研究失败不能直接用该转换输出。原始发布有明确known issue名单（缺腕帧、末动作F/T无效等）。

官方入口：
- <https://researchdata.tuwien.ac.at/records/0ewrv-8cb44>
- <https://researchdata.tuwien.ac.at/api/records/0ewrv-8cb44>
- <https://arxiv.org/html/2502.05086v2>
- <https://raw.githubusercontent.com/TUWIEN-ASL/REASSEMBLE/master/scripts/conversions/h5_to_rlds.py>

## 06　RH20T

- 记录ID：`rh20t`
- 使用定位：A/B：接触与多模态辅助主数据，非已验证的指令响应主数据
- 年份：2023
- 核验深度：论文数据采集与实验正文 + 官方下载页完整 schema + API README；未实读 episode 载荷
- 研究关系：训练接触相位、视觉/力觉交互状态，监督对象交互 latent；在任务内做prefix-conditioned后果预测。若命令不可得，将此数据用于 measured-EE-motion→object-response 模块，而不要用于command→actuator-response模块。
- 边界：["不要把有力觉等同于有质量/摩擦标签。", "不要把 gripper_command 推广为有完整 arm command。", "多视角计数会夸大与其他数据集可比的试验数。"]

官方入口：
- <https://rh20t.github.io/>
- <https://arxiv.org/pdf/2307.00595>
- <https://github.com/rh20t/rh20t_api>

## 07　RH20T-P / RH20T-Primitive

- 记录ID：`rh20tp`
- 使用定位：B：现成阶段标签，节省人工标注
- 年份：2024
- 核验深度：官方项目说明、annotation README 和读取代码；本轮未逐节阅读全文，未实读 annotation archive
- 研究关系：给latent更新加接触阶段/子任务监督，设计在接近、接触、推动、释放阶段不同更新强度；可以减少自制阶段标签，适合作为辅助而非单独核心创新。
- 边界：["来源与RH20T重叠，训练测试必须按原始episode去重。", "只据项目与代码核实，未将论文未知细节写成已确认。"]

官方入口：
- <https://sites.google.com/view/rh20t-primitive/main>
- <https://github.com/Zx55/cga-challenge/tree/main/data/rh20tp>
- <https://raw.githubusercontent.com/Zx55/cga-challenge/main/data/rh20tp/README.md>
- <https://arxiv.org/abs/2403.19622>

## 08　FurnitureBench

- 记录ID：`FurnitureBench`
- 使用定位：B：长程装配及模拟闭环补充
- 年份：2023 RSS；2025 IJRR扩展
- 核验深度：官方逐字段数据文档、机器人动作控制说明；未完整读IJRR扩展全文/下载episode
- 边界：纯成功演示；Franka impedance与Piper接口不同；数据集含joint_torques不意味着常用OXE转换保留，本文尚未核converted实际sample。

官方入口：
- <https://clvrai.github.io/furniture-bench/docs/tutorials/dataset.html>
- <https://clvrai.github.io/furniture-bench/>
- <https://clvrai.github.io/furniture-bench/docs/tutorials/furniture_bench.html>

## 09　PRISM: Precision and contact-rich Real-world Industrial Skill Dataset

- 记录ID：`PRISM_industrial`
- 使用定位：B/C：最新contact-rich补充，先核实际release
- 年份：2026预印本；作者repo标IROS2026（本次未独立核会议录）
- 核验深度：完整PDF§III数据及§IVprotocol；官方项目和repoREADME；未实际数据审计
- 边界：不是每条都有触觉FT；ModelScope页面存在但JS无法给完整文件schema，本次未取得episode，不放最高置信主线。

官方入口：
- <https://tengbo-yu.github.io/PRISM/>
- <https://modelscope.cn/datasets/Turboyuuuu/PRISM>
- <https://tengbo-yu.github.io/PRISM/assets/pdf/prism_paper.pdf>
- <https://github.com/Tengbo-Yu/PRISM>

## 10　RoboMIND 1.x（版本和机器人必须分开核验）

- 记录ID：`robomind1`
- 使用定位：B：跨平台验证与预训练备选
- 年份：2024
- 核验深度：论文数据方法正文 + 当前官方数据卡 + 官方完整 H5 schema v1.2 + 官方 loader 配置 + 质量问题仓库；数据载荷因HF权限门槛未下载
- 研究关系：先选AgileX具有master/puppet分离的真实子集，作为DROID后第二个本体验证；更低风险用途是视觉接触表征与动作先验。
- 边界：["官方utils注明UR1RGB/simulation/simFranka3RGB某些EE pose近常数，建议由joint+URDF做FK；使用前审计。", "部分Franka缺topcamera、部分子集BGR、仿真depth暂不可用等版本问题在官方文档出现。", "不能将同一puppet值的不同时间切片自动当成独立命令。"]

官方入口：
- <https://huggingface.co/datasets/x-humanoid-robomind/RoboMIND>
- <https://arxiv.org/html/2412.13877v1>
- <https://github.com/x-humanoid-robomind/x-humanoid-robomind.github.io/blob/main/static/all_robot_h5_info_v1.2.md>
- <https://github.com/x-humanoid-robomind/x-humanoid-robomind.github.io/blob/main/static/robomind.yaml>
- <https://github.com/Open-X-Humanoid/RoboMIND-dataset-utils>

## 11　RoboMIND 2.0

- 记录ID：`robomind2`
- 使用定位：A/B：有潜力的后续扩展，先取小子集审计
- 年份：2025
- 核验深度：论文方法/采集/模拟部分正文 + 项目页 + 官方ModelScope完整README及统一HDF5 schema；README匿名下载成功，未下载episode载荷
- 研究关系：挑包含master/puppet、腕摄、真实force记录的一种固定本体；先做几十轨迹字段审计，之后可构建跨本体辅助训练和teacher→视觉proprio student。其数字孪生可供另一个模拟研究分支。
- 边界：["统一schema列表不等于每条样本都有全部模态。", "不把1.x的数据缺陷或许可未经核实套到2.0，也不把2.0力觉字段套到1.x。", "不能凭sim_assets字段推断已提供每次真实交互的物理真值。"]

官方入口：
- <https://log2r.github.io/RoboMIND2.0/>
- <https://www.modelscope.cn/datasets/X-Humanoid/RoboMIND2.0>
- <https://modelscope.cn/api/v1/datasets/X-Humanoid/RoboMIND2.0/repo?Revision=master&FilePath=README.md>
- <https://arxiv.org/html/2512.24653v1>
- <https://github.com/Open-X-Humanoid/RoboMIND-Sim>

## 12　AgiBot World Beta

- 记录ID：`agibot_beta`
- 使用定位：B：成功策略/恢复阶段和视觉预训练
- 年份：2025
- 核验深度：论文§III数据采集/质量/失败恢复方法 + 官方完整H5 schema与数据卡；未下载载荷（HF gated）
- 研究关系：做阶段表征、错误恢复条件化学习、视觉语言动作预训练；对精细力学系统辨识的价值低于已有真实torque的DROID raw或经审计的2026子集。
- 边界：["双臂全身动作适配到Piper需要选择单臂任务及统一末端表示。", "2026非零effort/wrench证据不能追溯为Beta有效。", "有失败恢复演示不等于含可用于任意反事实策略评估的探索覆盖。"]

官方入口：
- <https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta>
- <https://arxiv.org/html/2503.06669v1>

## 13　AgiBot World 2026（按 Release/子集核验）

- 记录ID：`agibot2026`
- 使用定位：A/B：最新且确有可读载荷，补充力矩/阶段/交互证据
- 年份：2026
- 核验深度：官方README/公告/发布目录 + 一个PhysicalReasoning子集info/episodes/tasks + 一个Parquet episode载荷；RL/RichInteraction目录已查看，未实读其载荷；不是同行评审论文方法验证
- 研究关系：用于检查视觉/本体感觉的交互状态及训练期力矩辅助监督，借助现成instruction_segments做任务阶段相关的latent更新；另单独核验RL子集后才考虑接管/恢复或offlineRL。
- 边界：["一个非零样本只证明该样本，不保证全部release/episodes数据有效。", "PhysicalReasoning命名容易与物理参数辨识混淆。", "需要澄清take_over和intervened不一致的字段语义，禁止直接把全零reward喂给IQL后宣称有效RL基准。"]

官方入口：
- <https://huggingface.co/datasets/agibot-world/AgiBotWorld2026>
- <https://huggingface.co/datasets/agibot-world/AgiBotWorld2026/tree/main>
- <https://www.agibot.com/news/newsroom/post-129>
- <https://huggingface.co/datasets/agibot-world/AgiBotWorld2026/resolve/main/PhysicalReasoning/opensourcev4-20261001/lerobot/task_100347/02/meta/info.json>
- <https://huggingface.co/datasets/agibot-world/AgiBotWorld2026/resolve/main/PhysicalReasoning/opensourcev4-20261001/lerobot/task_100347/02/data/chunk-000/episode_000000.parquet>

## 14　Galaxea Open-World Dataset

- 记录ID：`galaxea`
- 使用定位：B：有明确target命令的跨平台备选
- 年份：2025
- 核验深度：官方完整数据卡与LeRobot schema、项目页；未读取episode载荷（HF gated），未完整阅读全文
- 研究关系：可选单臂静态操作task，作为DROID之外的6DoF cross-embodiment命令到响应验证；没有力觉的事实也适合检验只靠视觉proprio能保留多少性能。
- 边界：["6DoF不等于与Piper控制器/动力学一致。", "移动底盘/躯干引入额外混杂，优先固定底盘或剔除移动片段。", "有target字段只是文档级确认，下载后必须核对action与state数值关系。"]

官方入口：
- <https://huggingface.co/datasets/OpenGalaxea/Galaxea-Open-World-Dataset>
- <https://opengalaxea.github.io/G0/>

## 15　BridgeData V2

- 记录ID：`bridge_v2`
- 使用定位：B/C：预训练/基线，谨慎用于执行响应模型
- 年份：2023
- 核验深度：论文方法正文 + 官方项目/README + 官方JAX loader与OpenVLA动作转换实现；未下载episode载荷
- 研究关系：适合作为视觉/低成本单臂策略预训练和行为克隆基线；若研究目标包括控制延迟/跟踪误差，先解决raw命令语义，否则容易用结果反推结果产生泄露。
- 边界：["用下一状态差分作action再预测下一状态会将目标信息写入输入。", "这不是说Bridge数据坏，而是BC action relabel目标与执行响应辨识目标不同。", "若只研究给定末端实际运动时的物体响应，状态差分仍可作为运动条件，但不能称下发命令适应。"]

官方入口：
- <https://rail-berkeley.github.io/bridgedata/>
- <https://github.com/rail-berkeley/bridge_data_v2>
- <https://github.com/rail-berkeley/bridge_data_v2/blob/main/jaxrl_m/data/bridge_dataset.py>
- <https://github.com/openvla/openvla/blob/main/prismatic/vla/datasets/rlds/utils/data_utils.py>
- <https://rail.eecs.berkeley.edu/datasets/bridge_release/data/>

## 16　Open X-Embodiment（聚合入口）

- 记录ID：`oxe`
- 使用定位：C：按源检索和模型预训练入口，非新的独立物理数据集
- 年份：2023
- 核验深度：官方GitHub数据说明、RLDS约定及OpenVLA源dataset transforms；未对全部成员数据做载荷审计
- 研究关系：用于寻找可控小子集，或初始化视觉/动作先验；本课题先挑1–2个语义可审计源，保留原始模态与timestamps，不建议起步全量混训。
- 边界：["跨源latent可能只识别机器人/相机风格，不能据此称识别了物理变化。", "相同episode可能同时存在原始数据、OXE、repackedLeRobot，划分需基于源episode身份。", "数据越多不自动提高物理参数可辨识性。"]

官方入口：
- <https://github.com/google-deepmind/open_x_embodiment>
- <https://github.com/openvla/openvla/blob/main/prismatic/vla/datasets/rlds/oxe/transforms.py>
- <https://github.com/openvla/openvla/blob/main/prismatic/vla/datasets/rlds/utils/data_utils.py>

## 17　PhysProbe Dynamics Probing

- 记录ID：`D01`
- 使用定位：有条件使用：物理表征诊断辅助，不作为未经清洗的首选训练底座
- 年份：2026公开资源；数据卡仍称论文准备中
- 核验深度：实际小样本+完整相关采集分支+六任务元数据；没有训练模型或启动Isaac仿真。
- 研究关系：核对schema和统一坐标后，用Push/Strike研究历史中是否包含质量/摩擦相关信息及未来物体运动。Drawer缺失动作维度不能靠当前Parquet恢复，须另取完整原始日志或重新生成；当前Drawer仅适合观测条件下的状态预测，不用于完整命令到执行响应辨识。主闭环用可控ManiSkill记录完整命令。
- 边界：Push/Strike没有目标且success均True，不能用来训练或报告任务成功分类；部分对象位置与末端位置使用不同坐标系，须核平行场景offset。数据卡说明2026-04-23前力全零问题已修复，但样本非零不等于全库标签均正确。Peg/socket力为残差重建而非独立直接接触传感器。

官方入口：
- <https://huggingface.co/datasets/leesangoh/dynamics-probing>
- <https://github.com/Leesangoh/PhysREPA_Tasks>
- <https://raw.githubusercontent.com/Leesangoh/PhysREPA_Tasks/main/archive_data_collection/collect_sample_data.py>
- <https://huggingface.co/datasets/leesangoh/dynamics-probing/resolve/main/push/meta/info.json>
- <https://huggingface.co/datasets/leesangoh/dynamics-probing/resolve/main/push/data/chunk-000/episode_000000.parquet>

## 18　PhyDEX

- 记录ID：`D02`
- 使用定位：后续动态物理任务扩展；当前单臂慢速接触研究不优先
- 年份：2026-11预印本与公开资源
- 核验深度：论文§3数据构建与实验关键段落、官方仓库、HF实际metadata和一条Parquet；未做全库质量保证。
- 研究关系：若后续扩展到惯性和质量分布驱动的动态操作，可做强压力测试；当前更有价值的是借鉴任务/物理分组与显式记录GT的生成方案。
- 边界：原方法只保存成功投掷，缺失败覆盖；高速投掷的机器人速度/安全边界与Piper前期推物任务不同。视频低采样率不代表底层控制只有10Hz。

官方入口：
- <https://arxiv.org/html/2611.26565v1>
- <https://github.com/voanhhao3830/PhyDEX>
- <https://huggingface.co/datasets/haov3830/PhyDEX>
- <https://huggingface.co/datasets/haov3830/PhyDEX/resolve/main/meta/info.json>
- <https://huggingface.co/datasets/haov3830/PhyDEX/resolve/main/meta/episodes.jsonl>

## 19　ISdept/piper_arm 社区数据

- 记录ID：`D03`
- 使用定位：接口/视觉预训练补充，不能替代已核命令语义的动力学主数据
- 年份：当前公开社区资源；无本轮确认的正式论文归属
- 核验深度：官方发布者HF卡+info+一条Parquet；未核完整采集方法。
- 研究关系：仅在动作语义澄清后考虑做Piper视觉/格式兼容调试。研究主线优先采用可审计的DROID/NAD与模拟器，而非追求机器人名字相同。

官方入口：
- <https://huggingface.co/datasets/ISdept/piper_arm>
- <https://huggingface.co/datasets/ISdept/piper_arm/resolve/main/meta/info.json>
- <https://huggingface.co/datasets/ISdept/piper_arm/resolve/main/data/chunk-000/file-000.parquet>

## 20　IIT-DLSLab sim2real-robot-identification

- 记录ID：`D04`
- 使用定位：后期Piper执行模型适配参考，不计入今天可用训练轨迹数量
- 年份：2026当前公开工具链
- 核验深度：官方完整README；没有运行采集、校准或机器人运动。
- 研究关系：可学习机器人参数、质量/惯性/CoM和电机响应校准流程，尤其适合日后少量Piper校准；Piper L模型不等于用户Piper H的准确执行模型。

官方入口：
- <https://github.com/iit-DLSLab/sim2real-robot-identification>
- <https://raw.githubusercontent.com/iit-DLSLab/sim2real-robot-identification/main/README.md>

## 21　MIT Planar Pushing Dataset

- 记录ID：`MIT_Push`
- 使用定位：B：低维交互物理验证
- 年份：2016 IROS，原窗口外基础例外
- 核验深度：官方详细schema及数据采集/原论文相关方法
- 边界：可验证物体交互侧，不支持完整Piper执行/视觉链；旧数据没有因此失效，但应注明2016超原文献窗口。

官方入口：
- <https://mcube.mit.edu/push-dataset/>
- <https://arxiv.org/pdf/1604.04038>

## 22　OmniPush

- 记录ID：`OmniPush`
- 使用定位：C：高相关但完整数据可用性不足
- 年份：2019 IROS，原窗口外基础例外
- 核验深度：官方恢复公告、原schema/对象命名规则、原论文数据采集

官方入口：
- <https://web.mit.edu/mcube/omnipush-dataset/>
- <https://arxiv.org/pdf/1910.00618>

## 23　RoboCook

- 记录ID：`RoboCook`
- 使用定位：B/C：选可变形工具交互方向时有用
- 年份：2023 CoRL
- 核验深度：原论文§3及§6.2/6.3数据构建、官方README
- 边界：dynamics真实数据vsplanning由learned model合成数据必须分开。论文每tool约20min、raw→每段16keyframes，不能当原生30Hz完整响应。

官方入口：
- <https://github.com/hshi74/robocook>
- <https://arxiv.org/pdf/2306.14447>

## 24　RoboPack

- 记录ID：`RoboPack`
- 使用定位：C：近邻方法与小样本调试，不当全量主数据
- 年份：2024 RSS
- 核验深度：论文§IV数据/动作/任务、实际dataset.py和config
- 边界：训练30min/task是原论文实验规模不等于公开sample规模；需要触觉硬件或显式missing-modality适配，不能直接零改复现。

官方入口：
- <https://github.com/BoAi01/robopack>
- <https://arxiv.org/pdf/2407.01418>
- <https://raw.githubusercontent.com/BoAi01/robopack/main/dynamics/dataset.py>

## 25　CloudGripper-Push-1K

- 记录ID：`CloudGripper_Push1K`
- 使用定位：C：视觉交互表征，非action-conditioned主数据
- 年份：2024 IROS
- 核验深度：论文§III/IV及官方README
- 边界：VOT是因果视频→遮挡对象轨迹估计，不是输入futurecandidateactions预测physics的forward model。

官方入口：
- <https://github.com/cloudgripper/cloudgripper-push-1k>
- <https://arxiv.org/pdf/2310.02044>

## 26　ObjectFolder Real

- 记录ID：`ObjectFolderReal`
- 使用定位：C：物理感知预训练
- 年份：2023 CVPR
- 核验深度：官方详细下载与模态定义，未完整论文方法
- 边界：对象级感官采样与控制任务状态转移不同，没有已验证完整多步robotcommand-response-policyepisode。

官方入口：
- <https://objectfolder.stanford.edu/objectfolder-real-download.html>
- <https://objectfolder.stanford.edu/>

## 27　PhysObjects

- 记录ID：`PhysObjects`
- 使用定位：C：语义物理先验，不作交互世界模型数据
- 年份：2024 ICRA
- 核验深度：官方标注构造说明，未完整方法/原始标注文件
- 边界：标签主要人从外观判断的物理概念，不是测得m/μ。官方明确排除人难凭图像估计的friction；无command-response序列。

官方入口：
- <https://iliad.stanford.edu/pg-vlm/>

## 28　ViTacPhys

- 记录ID：`ViTacPhys`
- 使用定位：不列当前可下载候选
- 年份：2026预印本
- 核验深度：官方方法项目页和发布状态，未深读全文
- 边界：官网Code ComingSoon、Dataset ComingSoon；没有确认公开训练数据，不能用于先免采数据的当前启动计划。额外触觉灵巧手也与Piper配置不同。

官方入口：
- <https://vitacphys.github.io/ViTacPhys/>
- <https://arxiv.org/abs/2608.21355>

## 29　ManiSkill2

- 记录ID：`S02`
- 使用定位：复现特定旧论文时用
- 年份：2023
- 核验深度：已读官方HF数据卡/下载/许可，未下载HDF5。
- 研究关系：若近邻基线使用ManiSkill2，可固定相应版本复现；新项目优先MS3。
- 边界：官方明确MS2数据不预期直接迁移到MS3。

官方入口：
- <https://huggingface.co/datasets/haosulab/ManiSkill2>

## 30　RoboTwin 2.0

- 记录ID：`S03`
- 使用定位：Piper形态与多任务扩展第二阶段
- 年份：2025预印本 / ICML 2026
- 核验深度：读官方配置/采集文档和_base_task.py实际观测/执行代码；查询HF文件API；未下载130MB Piper zip或运行仿真。
- 边界：raw和XPolicyLab格式并存；RGB编码旧版/新版不同，要官方decode_image_bit避免通道交换；Piper腕部资产曾修复，需锁版本。

官方入口：
- <https://robotwin-platform.github.io/doc/usage/configurations.html>
- <https://robotwin-platform.github.io/doc/usage/collect-data.html>
- <https://github.com/RoboTwin-Platform/RoboTwin/blob/main/envs/_base_task.py>
- <https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/main/dataset/beat_block_hammer>
- <https://github.com/RoboTwin-Platform/RoboTwin>

## 31　RoboTwin-Phys

- 记录ID：`S04`
- 使用定位：跟踪/借鉴协议；不能列入当前开工数据依赖
- 年份：2026-09-22 preprint
- 核验深度：完整阅读论文§2、§3、§4与AppendixA-C；核官方GitHub目录、README实际下载状态。
- 研究关系：说明多因素物理鲁棒性基准已有；可研究在线适应和组合OOD，但不能把这些本身当未有工作。
- 边界：expert可行性筛选改变分布；成功demo偏置；nominal与physical分数来自不同来源协议，不能仅大幅掉分即排除其余混杂。当前不能用数据开始训练。

官方入口：
- <https://arxiv.org/html/2609.26292v1>
- <https://github.com/yefeng00/RoboTwin-Phys>
- <https://yefeng00.github.io/RoboTwinPhysTest/>

## 32　RoboCasa / RoboCasa365

- 记录ID：`S05`
- 使用定位：关节式物体/复杂任务的后续扩展
- 年份：2024 / 2026
- 核验深度：读官方dataset schema、registry、download脚本、dataset overview；未全量下载。
- 研究关系：选OpenDrawer/OpenCabinet或工具相关小任务作为结构方法跨任务检验；初版不必下载全部厨房数据。
- 边界：移动/多自由度embodiment与单Piper不同；rawMuJoCo states按官方为replay不能作为部署策略可见真值；v1.0.1 horizons扩大1.5倍需锁版本公平比较。

官方入口：
- <https://robocasa.ai/docs/build/html/datasets/using_datasets.html>
- <https://robocasa.ai/docs/build/html/datasets/datasets_overview.html>
- <https://github.com/robocasa/robocasa/blob/main/robocasa/utils/dataset_registry.py>
- <https://github.com/robocasa/robocasa/blob/main/LICENSE>

## 33　LIBERO

- 记录ID：`S06`
- 使用定位：通用操作基线/π系列接口验证，非物理适应主数据
- 年份：2023
- 核验深度：读官方README/下载地址；实际download API列出libero10文件；读create_dataset.py的step/记录代码。
- 研究关系：现成强基线多，适合训练loader/动作生成闭环跑通与对照；若主结论物理自适应，不能只报告LIBERO常规成功率。

官方入口：
- <https://github.com/Lifelong-Robot-Learning/LIBERO>
- <https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets>
- <https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/scripts/create_dataset.py>

## 34　BEHAVIOR-1K 2026 Challenge demos

- 记录ID：`S07`
- 使用定位：长任务/记忆扩展，当前物理小数据初版不优先
- 年份：2026；另有2025版本
- 核验深度：读2026官方数据/更新文档与HF卡；2025历史schema错误说明；未下载多TB。
- 研究关系：可用极小task/subtask片段做未来模型/长时记忆；单臂Piper不对应R1Pro移动双臂全行为。
- 边界：2025官方明确joint effort列无效（重放恢复state未step物理）；2026更新修正arm/gripper/trunk velocity、base局部坐标、depth，需固定最新数据revision，不能混旧版计算力学指标。

官方入口：
- <https://behavior.stanford.edu/challenge/dataset.html>
- <https://huggingface.co/datasets/behavior-1k/2026-challenge-demos>
- <https://behavior.stanford.edu/challenge/updates.html>
- <https://behavior.stanford.edu/challenge/archive/2025/dataset.html>

## 35　DyWA public simulation assets, policies and training

- 记录ID：`S08`
- 使用定位：非常相关算法与强基线；首版移植成本较高
- 年份：ICCV2025
- 核验深度：读official README/训练指南及icra_base.yaml，前轮已读论文方法。
- 研究关系：无需真实采集即可重训/运行物理适应基线。它是已做的重要先验，结构化latent必须对比或解释不直接可比。
- 边界：legacy IsaacGym/CUDA11.3/PyTorch3D栈与用户新96GB显卡需compatibility smoke test；不要直接当高质量可移植Piper动作数据。

官方入口：
- <https://github.com/jiangranlv/DyWA>
- <https://github.com/jiangranlv/DyWA/blob/main/dywa/exp/train/README.md>
- <https://github.com/jiangranlv/DyWA/blob/main/dywa/src/data/cfg/env/icra_base.yaml>
- <https://arxiv.org/html/2503.16806v2>

## 36　Diffusion Policy Push-T simulation dataset / environment

- 记录ID：`S09`
- 使用定位：算法调试/可证伪概念实验；不单独承担TRO实机结论
- 年份：2023
- 核验深度：读官方README及pusht_env.py全控制/reset/物理构建；未下载原zarr。
- 研究关系：最快查分解latent/在线更新是否超过flatlatent与history；可从同state分叉rollouts核模型动作排序。
- 边界：圆形pusher而非带电机链的真实机械臂，不能由该环境证明执行动力学跨Piper迁移；现成演示不自动包含物理组合变化。

官方入口：
- <https://github.com/real-stanford/diffusion_policy>
- <https://raw.githubusercontent.com/real-stanford/diffusion_policy/main/diffusion_policy/env/pusht/pusht_env.py>
- <https://diffusion-policy.cs.columbia.edu/data/>
