# OMX 发布权重在官方评估器的结果

R1-A0，`official_reproduction`，状态 `completed`。在 d54 以原始评估器、原始 pick_place 配置、官方原始参数和 5 条官方 test CSV 完成整轨回放。模型读取递推的模拟关节状态与对应时刻的实测电流、电压、温度。该测试衡量有实测遥测可用时的轨迹重建；对候选动作的前向预测见独立因果实验。[因果对照](CAUSAL_RUN.md)

| 官方轨迹 | 预测步数 | J1 / J2 / J3 / J4，度 | 单指夹爪，mm | 三轴力 MAE，N | Fz MAE，N |
|---|---:|---|---:|---:|---:|
| 空载 | 893 | 1.057 / 0.778 / 1.162 / 0.863 | 0.162 | 0.00003 | 0.0001 |
| 200 g | 696 | 1.012 / 0.902 / 1.420 / 1.205 | 0.197 | 0.2246 | 0.6703 |
| 300 g | 755 | 1.219 / 1.107 / 0.913 / 1.539 | 0.217 | 0.0767 | 0.2280 |
| 400 g | 788 | 1.082 / 1.999 / 1.550 / 1.881 | 0.202 | 0.1358 | 0.4044 |
| 500 g | 718 | 1.710 / 1.412 / 1.580 / 1.096 | 0.303 | 0.0879 | 0.2610 |
| 五条轨迹等权 | 3,850 合计 | 1.216 / 1.240 / 1.325 / 1.316 | 0.216 | 0.1050 | 0.3128 |

五条轨迹起点均来自各自 CSV 的首帧姿态。初速度和历史归零，随后保持任务完整时间线。上游 J6 复制 J5 的单指结果。`AVERAGE.n_steps` 是评估器写入的 1000，表中使用 5 条原始结果的实际总和。上游平均行不包含力指标，表中两列以五条逐轨迹力指标计算算术平均。x/y 的缺失标签在官方轨被写为零，三轴量和 Fz 量应分别阅读。[每个前缀与全轨 JSON](official_release/pick_place_eval.json) · [逐时刻预测、真值和门控输出](official_release/released_full_rollouts.tar.xz) · [原始日志](official_release/console.txt)

## 运行卡

| 项 | 实际记录 |
|---|---|
| 代码 | Dynamics-Modeling `541a93aac4368e73883e86a51f31a7add6bde059`，项目启动提交 `79105ea` |
| 官方数据 | 五个 test 文件各一条，完整字节与时序见 manifest |
| 模型与配置 | 官方发布 `omx_pick_place.pkl`，11,567,807 bytes，SHA-256 `ab62e141700fa67230170f758a79dc15ef24ff264d8669ba61a3b0d745c30acd`。配置 SHA-256 `d9630f97b8d8fbcad180475da756adbfcba4356b37569c13f80fe0f91c0a5215` |
| 时间与资源 | 北京时间 2026-12-03 16:17:03 至 16:17:33，评估程序 27.92 s，最大 RSS 1,616,372 KiB，5 秒采样的进程树显存峰值 790 MiB |
| 运行目录 | `/root/autodl-tmp/piper-round01/runs/r1/release_01` |
| 运行入口 | `bash scripts/r1/run_official.sh release release_01` 包装上游 `bash scripts/eval_pick_place.sh <verified-release> 0`，GPU 编号 0。此评估没有采样政策随机种子 |
| 环境 | 独立 venv，基于 d54 Python 3.12.3、CUDA 12.8；JAX/jaxlib 0.6.2，Flax 0.10.7，MuJoCo/MJX 3.3.7；使用基础镜像现有的只读 PyTorch 2.8.0+cu128 和 CUDA 库。上游建议的 Python 3.10 已变更，算法、选择和评分代码保持固定提交 |
| 恢复 | 发布文件和官方训练生成的选模权重含 raw/EMA 参数及特征统计。上游加载分支不恢复 optimizer/RNG/epoch 的联合状态，将此加载记为权重热启动 |

[官方权重资产](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/releases/tag/neuralactuator-weights-v1.0) · [运行环境](../../configs/r1/environment_freeze.txt) · [数据清单](../../data_manifests/r1/omx_manifest.json) · [可重建的准备步骤](../../scripts/r1/prepare.sh) · [执行入口](../../scripts/r1/run_official.sh) · [原始采样](official_release/resource_samples.csv)

对校验过的发布文件与第 500 次自训练快照逐项读取，两个文件的顶层键均为 `params`、`ema_params`、`feature_mean`、`feature_std`。每套参数树有 85 个叶子、1,441,838 个标量，36 维归一化量和所有权重数值都有限。没有保存优化器状态、RNG 或 epoch。[实际检查点结构](official_probe/checkpoint_structure.json)

## 原实现的动态核验

在独立进程运行原始 trainer 至 validation 函数构建，取出真实 `validate_step → loss_fn` 闭包。用原实现中的初始化和历史取值语句，在 5 条验证轨迹各选距其起点 64 帧的索引读取。q、v、history 分别绑定训练数组，五次均和对应训练索引一致。相对验证数组的最大初始位置差为 0.0476～0.4126，差值同时含原始弧度臂关节与米制单指夹爪。当前窗口的目标与当前 sensor 则按 validation 的数据读取。该实验定位了输入来源，尚无逐项修补后的官方损失对照。[闭包身份与逐索引值](official_probe/index_probe.json) · [运行日志](official_probe/console.txt)

同一批原始轨迹的 40,055 个有效转移中，训练使用 F[t+1]、评价使用 F[t]，两者实际有 80 行的力标签发生变化。训练的前向差分初速度在空载轨迹第 430 行得到复现，和后向差分有 0.3596 的最大差。训练组 32,124 行的 Fx/Fy 均缺失，Fz 有 20,827 行缺失，进入公开训练数组时这些值均为零，配置 `mask_invalid_force=false`。将第 24 行实测电流统一增加 75 mA、保持命令及状态不变，评估器特征第 10–14 通道数值改变。这些实测结果解释了两条研究轨需要不同输入与评分合同的原因。[探针代码](../../scripts/r1/probe_official.py)

另在 MJX 的 CPU 后端用同一份发布参数做了五组配对的完整回放。每组两条轨迹的全部候选命令和初始状态相同，从第 24 行起只把五路未来实测电流都加上 75 mA。五组在修改前的关节与力输出逐值相同，之后四个臂关节的平均绝对预测差达到 1.443～2.177°，单指预测差为 0.205～0.513 mm，Fz 预测差为 0.032～1.095 N。这里测量的是冻结模型对未来遥测输入的依赖，受控修改的电流未被解释为新的真实物理反馈。[干预结果](official_probe/telemetry_intervention.json) · [配对回放代码](../../scripts/r1/probe_released_currents.py)
