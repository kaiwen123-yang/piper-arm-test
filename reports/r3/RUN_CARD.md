# R3 运行卡

## 数据和版本

- 源仓 `kaiwen123-yang/piper-arm-test`，执行起点 `79105ea30c65ed95a543468909c2fbec8c3d89ba`。本轮新代码位于 `scripts/r3`。d54 上源仓为 `/root/autodl-tmp/piper-arm-test`，独立数据/环境/运行目录为 `/root/autodl-tmp/piper-round01`。
- DROID 策略源码 `9a29c832b4c81bf38401111f5e4cdddaca217581`。平台 `33ae6a67274f36d2e29525b86f23a56616ef43a7`，Octo `85b83fc19657ab407a7f56558a5384ae56fe453b`。平台和 Octo 的 d54 Git 拉取出现 HTTP 503 / early EOF；改由认证的 GitHub Git tree/blob API 提取本轮所读文件，以 Git blob SHA 逐个复核，并传到 d54。原始失败日志见 [首次](logs/source-first-attempt.txt) 和[重试](logs/source-second-attempt.txt)，精确文件见[平台清单](../../data_manifests/r3/droid_platform_source.json)和[Octo 清单](../../data_manifests/r3/droid_octo_source.json)。
- DROID 100：31 个分片，TFDS metadata 声明的载荷为 2,192,594,069 bytes，实下载的 31 个 TFRecord 对象为 2,192,595,669 bytes。差值 1,600 bytes 对应 100 条记录每条 16 bytes 的长度和校验字段。逐对象清单包含实际字节数、GCS generation、MD5、CRC32C 和本地 SHA-256。来源和版本可从[官方文档](https://droid-dataset.github.io/droid/the-droid-dataset)与[实际对象清单](../../data_manifests/r3/objects.json)对应。研究模型与原生小预算参考均使用一个训练种子 37。
- 研究模型训练机为 RTX PRO 6000 Blackwell Server Edition，PyTorch 2.8.0+cu128。先按训练/验证/测试机构划分，再拟合数值归一化与切窗；归一化参数随各运行发布。[研究环境锁](pip-freeze-research.txt) · [原生模型环境锁](pip-freeze-native.txt)

## 训练登记与模型选择

| 实验 ID | 协议及输入 | 更新和优化 | 验证选择 | 冻结测试、输出 |
|---|---|---|---|---|
| R3-transform | 官方 `droid_dataset_transform`、`robomimic_transform` 与锁定 Octo 取窗函数；TFDS 读取实际 episode | 无训练 | 不适用 | [真实变换](official_transform.json) |
| R3-wrist-policy | research_protocol；两帧腕 RGB + 本体；未来 16 帧命令监督 | 800 × 64，AdamW、1e-3 | 每 200 次核验，最小验证轨迹等权标准化 MSE；第 200 次 | [动作学习](wrist-policy/test.json) |
| R3-state-response / R3-wrist-response | research_protocol；给定整段记录绝对设定值的八拍跟踪，本体或加两帧腕图 | 各 800 × 64，AdamW、1e-3 | 每 200 次验证，按各自验证归一化 MSE 选模 | [本体](state-response/test.json) · [腕图](wrist-response/test.json) |
| R3-affine-command1 | research_protocol；当前候选命令、当前/上一拍实位共 7 个含截距的回归量 | 仅训练集普通最小二乘，无调参 | 一次拟合 | [系数与真实指标](command1_references.json) |
| R3-state-command1 / R3-wrist-command1 | research_protocol；仅一个本拍候选命令、两帧过去/当前本体与可选腕图 | 各 800 × 64，AdamW、1e-3 | 每 200 次验证，两者均选第 600 次 | [本体](state-command1/test.json) · [腕图](wrist-command1/test.json) |
| R3-native-ext | research_protocol；锁定 DROID 官方双外视原生扩散网络，调试规模、整机构留出 | 256 × 4，原生损失、颜色/裁剪增强、EMA、DDIM | 每 64 次固定噪声离线生成，按验证集轨迹等权归一化 MSE 选中第 256 次 | [原生模型逐案](native-exterior/test.json) 和[生成器原配置](native-generated.json) |

首批预算于北京时间 2026-12-03 16:15:51 写到 d54，研究小模型从 16:28:28 开始。补充的一拍前瞻预算于 16:37:19 写入，新模型从 16:37:23 开始。具体组数、可用信息及作用边界见[首批登记](../../configs/r3/protocol.json)、[补充登记](../../configs/r3/command1_amendment.json)及[结果说明](RESULTS.md)。

## 实际入口

以下命令的工作目录为 d54 源仓根目录。下载和训练分别置于 `piper-r3-data`、`piper-r3-prepare`、`piper-r3-learn`、`piper-r3-command1` 和 `piper-r3-native` 具名 tmux。三条 raw 中 RAIL 样本与调试集第一条轨迹具有同一原始采集会话。源文件校验或原生依赖故障均在项目目录内修复。

```bash
B=/root/autodl-tmp/piper-round01
P=/root/autodl-tmp/piper-arm-test
cd "$P"
bash scripts/r3/setup.sh env
bash scripts/r3/tf_env.sh
bash scripts/r3/setup.sh sources
/root/miniconda3/bin/python -u scripts/r3/download.py "$B/data/r3" data_manifests/r3/objects.json
/root/miniconda3/bin/python -u scripts/r3/download.py "$B/data/r3" data_manifests/r3/raw_objects.json \
  --raw-prefix robotics/droid_raw/1.0.1/AUTOLab/failure/2023-07-07/Fri_Jul__7_09:45:39_2023/ \
  --raw-prefix robotics/droid_raw/1.0.1/AUTOLab/success/2023-07-07/Fri_Jul__7_09:42:23_2023/
/root/miniconda3/bin/python -u scripts/r3/download.py "$B/data/r3" data_manifests/r3/matched_raw_objects.json \
  --raw-prefix robotics/droid_raw/1.0.1/RAIL/success/2023-04-17/Mon_Apr_17_14:48:05_2023/
"$B/envs/r3/bin/python" -u scripts/r3/prepare.py "$B/data/r3/droid_100/1.0.0" "$B/data/r3/cache" data_manifests/r3/episodes.json configs/r3/protocol.json
"$B/envs/r3/bin/python" scripts/r3/raw_audit.py "$B/data/r3" reports/r3/raw_audit.json
bash scripts/r3/research.sh
"$B/envs/r3/bin/python" scripts/r3/response_check.py "$B/data/r3/cache" data_manifests/r3/episodes.json "$B/runs/r3" reports/r3/response_check.json
bash scripts/r3/command1.sh
"$B/envs/r3/bin/python" scripts/r3/raw_issued.py "$B" "$P"
"$B/envs/r3/bin/python" scripts/r3/official_audit.py "$B/data/r3" "$B/upstream" data_manifests/r3/episodes.json reports/r3/official_transform.json
bash scripts/r3/native_env.sh
/root/miniconda3/bin/python -u scripts/r3/backbones.py "$B/data/r3/backbones" data_manifests/r3/backbone_objects.json
PYTHONPATH="$B/upstream/droid_policy" "$B/envs/r3/bin/python" \
  "$B/upstream/droid_policy/robomimic/scripts/config_gen/droid_runs_language_conditioned_rlds.py" \
  --name r3-100 --env droid --mod im --script "$B/runs/r3/native-config/train.sh"
bash scripts/r3/native.sh
"$B/envs/r3/bin/python" scripts/r3/collect.py "$B" "$P"
"$B/envs/r3/bin/python" scripts/r3/plot.py reports/r3
bash scripts/r3/bundle_research.sh
bash scripts/r3/bundle_native.sh
```

Git 传输失败时，在已认证 gh CLI 的开发机执行 `python scripts/r3/source_subset.py r3-source.tar.gz`，把 tar 包送至 d54 的 `$B/upstream` 解开；该路径也是本次原生 Octo 取窗核对的来源。单腕缓存由实际 JPEG 双线性缩放产生，动作策略使用成功且带语言标记的样本。回顾性和前瞻响应使用全部样本。真实数据的视觉骨干和相机坐标未迁移至 Piper。

## 权重与恢复

五个小模型的选定权重分别以 `selected-weights.pt.gz` 直接存于对应结果目录。解压可得到原始 PyTorch state dict，哈希见[产物清单](artifacts.json)。部署或评估需要一并读取该模型的 `normalization.json` 和输入类型。 `latest-training-state.pt` 还记录了 optimizer、NumPy sampler、Torch CPU/CUDA RNG 与最佳选择信息，本轮没有做进程中断后数值一致性恢复实验。原生 DROID 上游 `serialize()` 存储网络和 EMA；原生小预算只导出选中的推理 EMA。两种权重的单独载入只支持推理或热启动。训练、图表和数据处理均未连接机械臂。

研究小模型全套包 `r3-research-models.tar.gz` 为 3,405,730 bytes，SHA-256 为 `351e56be7936484cdd76d9c5ea1b0c818ce47ab06dad1852032769d9ac62c2f7`。D54 和独立归档盘两端逐件校验一致。公共下载入口由本轮总交付索引提供。官方 GCS 数据、原始视频和第三方公开预训练骨干均由原发布者提供。

原生外视模型的 `r3-native-exterior.tar.zst` 为 438,999,156 bytes，SHA-256 为 `97667bbc44d6430a7f0c463057a7de01573e2e735e0a8841e0b78c3a5be37c38`。包内有训练日志、实际配置、指标、split 和恢复脚本。对可匹配到公开 ResNet50 V1 的 159 个张量只分发逐位异或差量，其余来自本轮训练，DistilBERT 权重从官方获取。使用下列命令可恢复标准推理 EMA 文件；恢复时核验每个唯一张量的 SHA-256。制作端已将全部 794 个 state_dict 项与冻结权重逐一比对。[原始权重与差量哈希](native_weight_receipt.json) · [研究包](https://github.com/kaiwen123-yang/piper-arm-test/releases/download/round-01-20261203/r3-research-models.tar.gz) · [原生模型包](https://github.com/kaiwen123-yang/piper-arm-test/releases/download/round-01-20261203/r3-native-exterior.tar.zst) · [公开 ResNet50 V1](https://download.pytorch.org/models/resnet50-0676ba61.pth)

```bash
python scripts/r3/checkpoint_delta.py restore \
  --archive r3-native-exterior.tar.zst --base resnet50-0676ba61.pth --out r3-ema.pt
```

原生档也在独立进程实际重新采样了同一组 5 条留出轨迹（72 窗）。在新进程中分别装入已恢复的归档权重和原始 EMA，逐轨迹各指标的差值全为 0。与训练进程的历史数值相比，最大逐轨迹平移误差差值为 0.00865 mm，夹爪 MAE 最大差值为 1.42×10⁻⁵，超过初设的 10⁻⁶ 全指标容差。两种载入路径在同进程对齐，跨进程未达到逐指标完全一致。[独立重放回执](native_replay.json)
