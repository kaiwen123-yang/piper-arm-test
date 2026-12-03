# NeuralActuator 复现与因果研究协议

核查日期：2026-12-03。对象：`kaiwen123-yang/piper-arm-test` 的首轮研究计划。此文是已核源码的执行计划；本次未训练、未加载 checkpoint、未在 GPU 上执行、未写远程仓库。所有源码发现均来自静态阅读，应由后续真实运行补齐运行证据。

## 1. 首选与交付目标

**首轮选 OpenManipulator-X（OMX）`configs/pick_place.yaml`，完成一次原配置从零训练和真实评估；随后在独立研究轨中重新训练因果输入、按未知负载划分的模型。** 首轮不把 3 个机器人混在一起，也不将 NAD 与 DROID/FMB 的分离轨迹拼成同一次视觉—执行联合观测。

选择原因：

- 此配置是官方明确说明的单阶段 from-scratch 子集，含空载和 200/300/400/500 g 五种条件；配置列出 40 个训练 CSV、5 个验证 CSV、5 个测试 CSV。[S1][S2]
- OMX 的 `goal_pos*` 是领导臂实际发送的目标位置，CSV 有测得的状态和电流；比使用未来状态合成动作的 Franka 分支更适合先验证命令—执行建模。[S3]
- 先复现 4 个旋转关节与夹爪的执行动态，范围足够明确；能够找到失败原因和建立后续算法对照。它不等于 Piper 六轴模型，不具备现成视觉策略或物体接触世界模型。

首轮必须产生的实际结果是：发布权重评估 JSON/轨迹、一次从零训练的日志与 checkpoint、该训练结果的官方评估 JSON/轨迹、方法差异登记，以及独立研究轨至少一个经过真实训练和评估的基线。仅跑下载校验、数据审计或 smoke test，不算复现完成。

## 2. 已固定的上游版本与证据级别

官方仓库：`Frank-ZY-Dou/Dynamics-Modeling`；目录：`NeuralActuator/`。

- 仓库 HEAD：`541a93aac4368e73883e86a51f31a7add6bde059`，提交时间 `2026-11-17T02:39:38Z`。这是整个仓库的 HEAD，不是声明 NeuralActuator 在该日发生了方法更新。[S0]
- 已读取：README、requirements、OMX train/eval/loader、Transformer 实现、dataset 文档、pick_place 配置及脚本、weight_all 三阶段配置及脚本。
- 本文的源码引用全部固定上述 commit。后续克隆应固定同一 SHA，不能只写“main 最新版”。
- 已通过 GitHub Releases 元数据核实发布文件名、路径和声明的 SHA-256；本次没有下载权重，不能声称本地 hash 已验证。
- 未完成项：数据 CSV 全量 hash 清单、下载后 checkpoint hash、真实依赖解析与冻结、GPU/JAX/仿真可执行性、训练数值和复现误差。

建议新仓库保存上游为独立 checkout/submodule，另建本项目 runner、配置和报告；保留上游许可证与来源。具体目录可以采用 `external/Dynamics-Modeling/`。这是建议的目录结构，本次没有创建该 checkout。下文所有可执行命令的 **cwd 都是完整上游 checkout 的 `NeuralActuator/`**，若采用该结构则是 `piper-arm-test/external/Dynamics-Modeling/NeuralActuator/`。不能在新仓库根目录直接运行这些相对路径命令。

## 3. 安装与资源边界

官方 README 的环境步骤如下，cwd 为上游 `NeuralActuator/`；属于“源码核实、尚未执行”：

```bash
conda create -n neural_actuator python=3.10 -y
conda activate neural_actuator
pip install -r requirements.txt
python -c "import jax; print(jax.devices())"
```

`requirements.txt` 包含 `jax[cuda12]>=0.5.0`、`flax`、`optax`、`mujoco>=3.2.0`、`mujoco-mjx>=3.2.0`、`numpy`、`pandas`、`pyyaml`、`torch`、`tensorboard`、`tqdm`、`opencv-python-headless`、`scikit-learn`、`scipy>=1.10`。[S4]

这是带版本下界的依赖清单，不是完整 lockfile。第一次跑通后记录 Python、pip 冻结结果、JAX/jaxlib/CUDA 插件、MuJoCo/MJX、GPU 型号、驱动、系统与环境变量；若为兼容新显卡更改版本，登记为环境偏差，不能悄悄修改算法。

官方脚本设置：

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
```

训练先放在 96 GB 显存的桌面/云 GPU 环境。显存容量不能直接推出该配置的实际吞吐或编译时间；本次未测，不给运行小时数承诺。Orin NX 16 GB 暂不承担 JAX/MJX 训练或依赖复现任务；后续部署要单独验证模型导出、Jetson 软件栈、延迟和数值一致性。官方 GPU evaluator 对带归一化的 checkpoint 明确拒绝 `--use_cpu` 路径，因此不要将 CPU 备选当成相同评估协议。[S7]

## 4. 数据与权重路径

### 4.1 首轮数据

数据位于上游 `NeuralActuator/data/`，官方说明已随仓库提供，HF 镜像为 https://huggingface.co/datasets/frankzydou/NAD 。首轮只需下列五个任务目录：

| 条件 | 相对目录 |
|---|---|
| 空载 | `data/weight/pick_place_no_force/` |
| 200 g | `data/weight/pick_place_object_200g/` |
| 300 g | `data/weight/pick_place_object_300g/` |
| 400 g | `data/weight/pick_place_object_400g/` |
| 500 g | `data/weight/pick_place_object_500g/` |

每个目录配置使用 `train/001.csv` 至 `train/008.csv`、`validation/001.csv`、`test/001.csv`。[S2] “40/5/5”是配置中的文件数，不是已经完成内容去重后的独立样本数。每个 split 都包含同样的五种负载，因此官方测试检验同一负载条件的新重复轨迹，**不是未见负载泛化测试**。

必须先生成只读文件清单，记录 relative path、bytes、SHA-256、行数、列名、时间戳范围、重复 group 和物理条件。已有跨子集重复的经验只能作为检查理由；不能将曾在 Franka 样本发现的重复直接推广为 OMX pick_place 也有泄漏。

### 4.2 发布权重

发布页：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/releases/tag/neuralactuator-weights-v1.0 。

首轮权重：

- 文件 `omx_pick_place.pkl`，本地约定放为 `checkpoints/omx_pick_place.pkl`。
- 直接资产 URL：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/releases/download/neuralactuator-weights-v1.0/omx_pick_place.pkl
- GitHub 元数据大小：11,567,807 bytes。
- GitHub 元数据 digest：`sha256:ab62e141700fa67230170f758a79dc15ef24ff264d8669ba61a3b0d745c30acd`。
- HF 镜像：https://huggingface.co/frankzydou/NeuralActuator 。

资产在本次尚未下载/反序列化；上述 digest 是发布平台声明，不是本地重算结果。下载后再校验，保留来源、获取时间和 hash。预训练权重用于发布结果核验，不可拿它初始化未知负载研究轨，因为官方 pick_place 权重已看过全部五种负载。

## 5. 原始模型究竟学什么

### 5.1 输入、滚动状态与输出

OMX CSV 的真实字段多于模型输入；官方 36 维特征为下表。[S3][S5]

| 维度 | 字段 | 在 rollout 中的来源 |
|---|---|---|
| 0–4 | `goal_pos1..5` | 该步 CSV 目标命令 |
| 5–8 | `pos1..4` | 当前模拟关节位置替换 CSV 值 |
| 9 | `aperture` | 当前模拟夹爪位置，转换为 mm |
| 10–14 | `current1..5` | **该步 CSV 实测电流，mA** |
| 15–19 | `vel1..5` | 当前模拟速度替换 CSV 值 |
| 20–24 | `volts1..5` | 该步 CSV 电压 |
| 25–29 | `temp1..5` | 该步 CSV 温度 |
| 30 | `goal_aperture` | 该步 CSV 夹爪目标，mm |
| 31–34 | 目标与当前位置差 | 由模拟位置重算 |
| 35 | 夹爪目标误差 | 由模拟夹爪位置重算 |

Transformer 读取 8 帧历史加当前帧，36 维投影到 hidden 192，4 层、4 heads、FFN 384、mean pooling、gated attention，torque 路径的中间 latent 维数为 96。输出 5 维 actuator surrogate、3 维 raw force、sigmoid gate，最终 force 是 gate×raw force；另有 5 维 motor condition 头。[S2][S6]

几个不能偷换的语义：

1. 这 5 维 actuator 输出包括 4 个臂关节和滑动夹爪的驱动；不能称作 Piper 六轴关节力矩。
2. `latent_dim:96` 是解码头的中间维数，不代表原文已经学得“执行因素/物体因素”的可识别结构化 latent。
3. 原始网络无 RGB/RGB-D 输入。NAD 视频是 session recording，官方 dataset 文档说明未与 CSV 逐帧同步。[S3]
4. CSV 的 `pwm`、预留 `force_gripper_*` 并未进入上述特征。force 是监督标签，不是当前 36 维输入。
5. 训练仿真关闭 contact solver。pick_place 配置没有开启 `apply_external_force`，其默认值为 false，预测 force 不再作为外力回注该 rollout。驱动头通过轨迹监督吸收未建模负载及误差，不能据此宣称已辨识到真实电机力矩或正确分离外力。[S5]
6. 在训练和评估的长 rollout 中，模拟 q/v 持续递推，但电流、电压、温度仍逐步来自整段录制 CSV。可以检验“给定实测 telemetry 的重建/条件预测”，不能直接检验“只给候选未来命令的动力学预测”。

### 5.2 监督和损失

`load_dataset` 从 `pos1..4` 加 `aperture/1000` 构造 5 维状态目标；loader/simulator 将 `aperture` 当单指滑动位置使用，应沿用代码定义，不能将 evaluator 的 mm 误差直接改称两指完整开口宽度误差。

pick_place 的力标签不是独立 F/T 传感器真值：持物时 `force_z=-mg`，其余时候为 -999；x/y 始终为 -999。默认 loader 把 -999 变为 0，且该配置 `mask_invalid_force:false`，因此零标签进入 force loss 与 gate 的无接触标签。[S2][S3][S5]

原始损失为固定权重：

`100 × (arm_SmoothL1 + 0.02 × gripper_SmoothL1) + 30 × force_loss + 1 × gate_BCE + 0 × condition_loss`。

臂位置误差先用 rad，夹爪误差先转 mm；force 用三轴 mean SmoothL1，非零力样本 focal weight 为 5。gate 由标签力范数是否超过 0.01 得到。日志有 “Learned Weights” 字样，但当前源码在 loss_fn 里使用固定配置权重，不应照日志标题写成可学习损失权重。[S5]

## 6. pick_place 的确切训练与评估配置

| 项目 | 官方值及解释 |
|---|---|
| 随机种子 | 脚本 `--seed 0`；配置若提供 seed 会覆盖 CLI，此配置没有 |
| 优化步上限 | `epochs:100000`；源码每个所谓 epoch 采样一个 batch、更新一次，不是完整扫一遍数据 |
| batch | 16 个轨迹内 rollout 窗口 |
| rollout curriculum | epoch <2000 为128步，<5000为256步，此后320步 |
| data_dt | 0.017 s，downsample=1；每数据步4个MJX积分子步 |
| 优化器 | AdamW，lr 1e-4，cosine，warmup1000，weight_decay1e-4，grad_clip1 |
| EMA | decay0.999；本配置未开启 `use_ema_params` 或 `eval_ema_params`，默认 evaluator 读取 raw params |
| 初始位置扰动 | 前4关节 std0.15 rad |
| feature normalization | 仅用 train 统计，带逐通道 std floor，z-score后截断到[-10,10]；stats存入checkpoint |
| 执行限制 | qvel_clip10；夹爪驱动clip1.5；关节驱动clip5 |
| validation | 每10次迭代，独立 val CSV 采样窗口 |
| test replay | 每100次迭代，在 test CSV 的完整轨迹上运行 |
| 原始停止条件 | 各 test task 全轨迹每个臂关节 MAE<0.8°，夹爪<0.15mm，并满足力阈值0.25N |
| condition | loss权重0；不能将输出分类指标用作已训练的故障识别效果 |

上述阈值是官方控制流程参数，**不是本项目已达到的性能**。[S2][S5]

官方 evaluator 从每条轨迹第一帧 q 开始，速度为零、history为零，然后自回归模拟。报告前10/100/200/300/400/500/600步的累计前缀 MAE及完整轨迹MAE；不是在整个测试集任意起点重复滑窗后的平均预测误差。J1–J4 为 degrees；J5 为单指 mm；J6 复制同一个夹爪误差，不能计为另一个独立关节。pick_place 的 `Force`/`ForceAll` 为全三轴平均绝对误差，另有 `ForceZ`；由于 x/y 标签由 sentinel 变0，三轴平均可稀释真正有标签 z 轴的误差，应完整保留指标并单独解释 ForceZ。[S7]

## 7. 必须披露的源码问题：原样复现与研究修正分开

| 发现 | 精确位置 | pick_place 是否触发 | 处理原则 |
|---|---|---|---|
| 用 test 选择 best checkpoint | trainer L2150–2255；`max_joint_error=max(mean_task_J1,...,mean_task_J4)`；L2238默认分支保存 best_test | **是**。eval_interval=100，test_datasets非空，save_best_by默认mae | A轨保留并注明 test-selected；B轨只能由 validation 选择 |
| 用 test 决定早停 | trainer L2327–2395，各任务全轨迹 joint/gripper/force阈值判定并break | **是**。配置阈值有效；是否真的触发break取决于训练结果 | 即使A最后报告best_val，也仍受test停止影响，不能叫完全无偏测试 |
| 训练与评估的力时刻不同 | trainer L1761–1765：输入sensor[t]而force target[t+1]；evaluator L509–514：state target[t+1]、force target[t] | **是**。force_loss_weight=30且有力列 | 未来监督标签本身不是泄漏，但预测定义/评分时刻不一致；A披露，B预先决定同一时间定义 |
| 训练初始速度用了未来状态 | loader L218–221：`v[t]=(q[t+1]-q[t])/mean_dt`；`rollout_single` L1427–1428用它初始化 | **是**，不依赖可选velocity loss；当前velocity loss默认0并不消除该问题 | A保留；B用实际可用测量或后向差分，测试起点不能读q[t+1] |
| 验证初始状态和history闭包使用train数组 | trainer L889、893–894绑定train数组；`rollout_single` L1427–1428/L1458引用它们；`validate_step` L1669–1680调用同一loss_fn；L1928–1950传入val目标和当前sensor窗口 | **按静态代码会触发**：独立val_datasets存在，但没有传入val q/v/history数组；全文无val_q_traj_jax | A记录公开代码实际行为，不能把best_val自动当可靠验证；B显式传入对应split数组，并检查隔离性 |
| -999当零监督与无接触标签 | loader L159–207、loss L1319–1372；config L47 | **是**，mask_invalid_force=false | B不能把“未知力”一律当测得零。仅改mask_invalid_force还不够，gate仍无mask |
| 多步用未来录制telemetry | trainer step_fn L1153–1198、batch L1762；eval single_step L281–300及CSV预组装 | **是** | A称 telemetry-conditioned replay；B候选动作预测不准访问预测起点后的实测电流/电压/温度 |

以上是源码静态核查的结果，尚未运行验证，不对未观察到的训练数值或最终影响大小作断言。尤其 validation 混用数组，应在实际执行前写一个针对 split 标识的最小隔离检查；不需要因此阻断 A 轨公开程序行为复现，只需将其评估解释降级并保存问题报告。

另外，trainer 内有 qpos NaN 时用该步 target_pos 替代的路径（L1267附近）。A轨应记录非有限损失/参数、仿真失败与被跳过更新；B轨不可用真值修补失败后仍把结果当正常预测，应将其计为失败并报告。不要仅以 JSON 中误差有限断定仿真没有失效。[S5]

## 8. A轨：官方忠实复现

### A0：先评估发布权重，取得可追溯参考

以下命令由上游脚本逐字核实，cwd均为完整上游 `NeuralActuator/`。执行前需已经下载并校验 `checkpoints/omx_pick_place.pkl`：

```bash
bash scripts/eval_pick_place.sh checkpoints/omx_pick_place.pkl 0
```

GPU参数0是 `CUDA_VISIBLE_DEVICES` 设备选择，不是seed。脚本写 `outputs/pick_place_eval.json`、对应LaTeX表及 `outputs/pick_place_rollouts/`。每次执行会复用这些输出路径，runner须在下一次评估前将本次结果连同checkpoint hash归档；不能评完几个checkpoint后只剩最后一份 JSON。[S8]

验证级别：脚本、参数、权重资产路径已核实；权重尚未下载，评估尚未运行。此项只核验发布权重行为，不构成训练复现。

### A1：原始配置从零训练

cwd同上；不需要预训练checkpoint，不设置resume_from：

```bash
bash scripts/train_pick_place.sh 0
```

该官方脚本实际调用：

```bash
CUDA_VISIBLE_DEVICES=0 python train_actuator_diffsim.py \
    --train_config configs/pick_place.yaml \
    --seed 0 \
    --log_dir outputs/logs_pick_place \
    --model_out outputs/pick_place_params.pkl
```

原脚本已设置 headless 环境变量。单独直接调用Python时需同样设置这些变量。两种写法二选一，不能重复启动两次训练。[S8]

首个100次迭代周期内必须观察到真实 optimizer 更新、训练和验证日志、test evaluator运行及checkpoint产生，随后继续完整原配置，直到官方早停或上限；不要把这100次迭代的运行结果当收敛复现。若需要另做短训练诊断，将其另列为 smoke，epochs更改会连带改变cosine调度，因此不能混入A1正式结果。

真实输出：

- 日志目录：`outputs/logs_pick_place/run_YYYYMMDD_HHMMSS/`，含stdout日志与TensorBoard事件。
- `outputs/pick_place_params_best_train.pkl`。
- `outputs/pick_place_params_best_val.pkl`。
- `outputs/pick_place_params_best_test.pkl`。
- 周期性的 `outputs/pick_place_params_last.pkl`。
- 正常退出最终模型为 `outputs/pick_place_params.pkl`。注意周期性的 *_last 不保证就是最后一个优化步。

checkpoint包含params、feature_mean/feature_std、ema_params，但不是完整 optimizer/RNG/epoch 状态。不要未经验证便声称可以完全续训；官方pretrained_path/resume_from是权重热启动语义，需查明并记录。[S5]

验证级别：命令、配置及输出命名已核实；GPU兼容性和训练均未实测。

### A2：评估自己训练的模型，分开记录选择规则

cwd同上。先运行原评估脚本：

```bash
bash scripts/eval_pick_place.sh outputs/pick_place_params_best_test.pkl 0
```

归档该结果后，再运行：

```bash
bash scripts/eval_pick_place.sh outputs/pick_place_params_best_val.pkl 0
```

最后可评估正常退出的模型：

```bash
bash scripts/eval_pick_place.sh outputs/pick_place_params.pkl 0
```

这些文件必须来自已经完成的A1；本次未生成或读取这些训练权重。A2结果表的标签分别是“公开程序 test-selected”“公开程序 validation-selected（有已知validation初始化问题且训练test早停）”“公开程序最后模型”，不把后两项包装成新的无偏研究协议。

A轨验收：能够从来源和配置重跑、产出有效日志/轨迹、明示离公开参考的差异与已知源码问题。成功不应定义为必须追到某个漂亮数值；若不一致，先定位版本、数据、参数选择、EMA、积分器、依赖、单位和失败处理，所有改动进入登记。

## 9. B轨：重新划分、严格限定输入的因果研究协议

B轨是新的实验协议，**不是只换A轨的test名单再加载已训练全负载模型**。至少重新训练一次经过修正的基线；不继承A轨已看过held-out负载的权重、feature统计、缓存或checkpoint选择信息。

本节是待实现协议。上游没有现成实现以下功能的完整命令；本次不编造 `train_causal.py`、`--causal` 或 `--heldout_mass` 等入口。新仓库实现后再补经过实际参数解析与训练验证的运行命令。

### B1：先建立可比较的 held-out 条件

推荐第一主任务为“未见负载300g”的插值测试：

- train：空载、200g、400g、500g各原train/001–008，共32个文件候选。
- validation：上述4种条件的原validation/001，共4个文件候选。
- unseen test：300g的全部10条独立轨迹；按内容重复group修正后冻结。300g的任何完整轨迹都不能参与预训练、归一化、架构选择或早停。
- seen test：训练四种条件的原test/001，仅在最终报告时作同条件重复轨迹的参照。
- 然后重复“500g held-out”的外推测试；train为0/200/300/400g，验证来自这些训练条件，500g全部独立轨迹作测试。两种任务分别训练/选择模型，不能合并成一个“泛化”分数。

上述32/4/10为去重前设计，不是已验证的独立文件数。所有trajectory、重复group和物理条件分组先于窗口采样；禁止随机拆相邻帧。归一化仅从各自train集计算。先把这些split和随机种子写入manifest，再开始B轨训练。

测试时允许从 held-out 条件的**已发生交互前缀**适应，这是测试时适应协议；允许范围、预算、更新对象预先固定，不能将查询段真值用于选择超参。每条测试轨迹开始重置模型/latent/optimizer，区分“一次初遇”与“累积多次交互”两种设置。

### B2：统一“决策时刻可得到什么”

为每个通道记录 observation timestamp、availability time 与 command timestamp。NAD 同行字段不自动证明严格先观测后发命令的总线顺序；需要检查采集实现，并对延迟假设做预先规定的敏感性分析。

最保守的首个预测任务是：基于已发生的状态/命令/电流历史与当前待预测区间的目标命令，预测下一状态。来自预测起点之后的电流、电压、温度、force、q、dq均不得作为模型输入；q[t+1]可作训练监督，不能用于构造当前速度或归一化当前窗口。

- 初始速度用确实可用的遥测或后向差分，统一train/eval；对时间戳不规则情况显式处理。
- 修复validation的split数组传递；增加一次明确的train/val初始化与history来源隔离检查。
- force预测选定同一语义，例如从时刻t输入预测F[t+1]，训练和评估都按此对齐。若做同刻虚拟力传感，则单独评价F[t]，不要把两种任务混报。
- weight的-mg是派生标签，作为训练辅助监督或oracle对照明确标注；测试适应器输入不得包含质量目录名、真实质量、-mg、接触真值标签。
- 缺失力要有逐通道有效mask。gate有效性与force有效性分开定义，不能仅设置mask_invalid_force=true后沿用对所有缺失标签的gate=0监督。
- 多步预测时不能继续逐步读未来实测电流。可以使用仅依赖过去的电流预测分支、明确保持电流不变的简单baseline、或不使用电流的模型；各方案须独立训练/评估。给定整段录制未来命令的重放也只是该命令序列条件下的离线预测，不能自动代表任意新动作的反事实可靠性。
- 修正后的训练不在循环内读test；checkpoint与早停只依赖validation。测试集锁定，最终一次性评估。

### B3：最小首轮训练矩阵

第一轮不要同时引入大视觉模型与多因素latent，把命令—执行适应是否有增益先做实：

| 运行 | 必须真的训练/评估什么 | 回答的问题 |
|---|---|---|
| B0 | 修正数据/初始化/时间对齐后的因果执行基线；相同容量、8帧history；无测试时参数更新 | 脱离未来telemetry与test选择后，基础可预测性如何 |
| B1 | 与B0相同基础模型，加入固定预算的测试时简单更新对照，如末层/小adapter；只用过去已完成transition | 改善是否仅来自常规短时更新 |
| B2 | 明确的低维条件latent/更新机制，与B1共享可见数据、参数预算和评估起点 | 结构化条件估计是否超过同预算简单适应 |
| B-oracle | 仅作能力上界，显式给真实payload标签或其派生量，结果单列 | 数据能否支持条件差异；不是可部署方案 |

B0应先完成真实训练，再训练/评估B1、B2的需要训练部分；如果B1是在同一个B0基础权重上做测试时更新，也必须执行实际更新和测试，不能仅列框架图。至少首个held-out设置完成后才扩展第二个。多seed统计从可运行基线扩展；本计划建议正式比较用3个seed，这是拟定实验预算，不是官方设置或已完成结果。

适应预算可预注册为0/8/32/128个**已完成的transition**，不将frame和transition混为一谈。为避免“128帧结果更好只是任务阶段更容易”的混淆，一组比较固定同一个query起点，只变化可用于更新的过去transition数量；另一组用严格先预测、后观测、再更新的prequential曲线报告随时间的适应过程。不能用真值force定义测试起点或提前判定接触。

报告每负载、每轨迹、各预测跨度的关节角误差、夹爪mm误差、有效标签上的ForceZ MAE、接触/持物阶段区分（阶段标签仅用于事后评分时说明来源）、非有限/发散比例、更新预算与推理/更新时间。置信区间以轨迹/条件为重采样单位，不把相邻帧视为独立样本。

### B4：NAD阶段结论的上限

即使B2显著优于B0，也只能先说明在此平台、此任务、此数据分布中，过去交互帮助未知负载条件的执行预测/适应。它仍不能证明：

1. 执行因素与物体因素已因果分离。pick_place主要变化是负载，缺乏两类因素独立交叉操纵。
2. 改善了真实任务成功率或闭环控制。离线轨迹预测MAE与控制收益分别检验。
3. 能对任意新候选命令可靠rollout；离线数据的动作覆盖和遥操作反馈相关性仍有限制。
4. 能将OMX权重直接部署到Piper H。关节数、执行器、总线反馈、控制接口、单位与机械模型都不同。
5. 学得视觉—物理联合模型，或任务相关更新已经成立。NAD首轮没有同步视觉输入，也没有新策略执行与任务奖励的完整证据。

下一层需要在同一个可交互仿真环境内，独立操纵执行器/控制器参数和物体物理参数，比较相同闭环控制器下有无适应的任务成功、误差、接触/安全指标和计算预算；然后再设计少量Piper实机验证。这是对研究证据的扩展，不是把不同robot数据相加即可替代。

## 10. 原始方法改动登记：每次跑前冻结

每个run保留 `method_changes` 记录，至少包含以下列：

| 必填项 | 内容 |
|---|---|
| run_id / track | A-original、A-diagnostic或B-research；不能混名 |
| upstream SHA / project SHA | 固定源码来源及本地patch |
| source location | 变动的文件/函数/配置键 |
| original behavior | 上游原行为与证据链接 |
| new behavior | 修改后的精确语义 |
| reason | 兼容性、明确bug、研究假设或计算预算 |
| affected claim | 哪个论文表、指标或可解释结论受影响 |
| fairness | 所有对照是否使用同样改动；若否说明原因 |
| data provenance | 数据revision、manifest hash、去重规则、split、规范化来源 |
| checkpoint selection | 原始/EMA、best_train/val/test/last、停止规则、恢复语义 |
| validation | 静态核查、最小执行、训练、完整评估分别是否完成 |

优先登记项目：依赖版本；特征顺序和单位；history/速度初始化；force目标时刻与缺失处理；未来telemetry；模型架构；损失权重；仿真模型/积分器/接触；clip/NaN处理；split；seed；训练步数/课程；EMA；评估窗口；checkpoint选择与早停。

**原则：修正后可能更合理，但已经不再是完全原样复现；提升也不能只归因于新算法。** B0、B1、B2必须共享同一组公共修正，用B0隔离“协议修正”与“算法机制”的贡献。

## 11. 后续官方 weight_all 链

首轮pick_place完成后，可扩展官方9任务weight_all，继续保留A/B两轨。官方完整发布配方如下。[S1][S9][S10][S11]

```bash
bash scripts/train_weight_all.sh 0
bash scripts/train_weight_all_ft1.sh 0
bash scripts/train_weight_all_ft2.sh 0
```

cwd均为上游 `NeuralActuator/`；脚本已核实，训练未执行。三条要顺序执行：

- ft1配置 `resume_from: outputs/weight_all_params_best_test.pkl`。
- ft2配置 `resume_from: outputs/weight_all_ft1_params_best_test.pkl`。
- ft1/ft2开启 `eval_ema_params:true`，另追踪以test选出的EMA checkpoint。
- 发布Table3的全9任务结果对应 `omx_weight_all_ema.pkl`，不是单独scratch阶段。
- 原始三阶段本身继承test选checkpoint；研究轨不能直接照抄此选择逻辑。

发布EMA资产：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/releases/download/neuralactuator-weights-v1.0/omx_weight_all_ema.pkl 。发布元数据SHA-256：`e77c3c0cd9df65038be0037719037a33e1715c37c5950a24bddb572f6db2c62b`。本次未下载。

## 12. 固定版本来源索引

- [S0] 仓库commit：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/commit/541a93aac4368e73883e86a51f31a7add6bde059
- [S1] README（数据、训练、发布结果选择规则）：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/README.md#L143-L277
- [S2] pick_place完整配置：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/configs/pick_place.yaml
- [S3] dataset schema与标签来源：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/docs/dataset.md
- [S4] requirements：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/requirements.txt
- [S5] OMX trainer/loader：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/train_actuator_diffsim.py
- [S6] Transformer实现：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/models/transformer.py
- [S7] OMX evaluator：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/evaluate_actuator.py
- [S8] 训练脚本：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/scripts/train_pick_place.sh
- [S8续] 评估脚本：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/scripts/eval_pick_place.sh
- [S9] weight_all scratch配置：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/configs/weight_all.yaml
- [S10] weight_all ft1配置：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/configs/weight_all_ft1.yaml
- [S11] weight_all ft2配置：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/configs/weight_all_ft2.yaml

