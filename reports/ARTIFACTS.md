# 第一轮可取得的产物

[GitHub Release](https://github.com/kaiwen123-yang/piper-arm-test/releases/tag/round-01-20261203) 保存完整视频、数值轨迹、checkpoint 和日志。下载后可按各线的 SHA-256 清单核对。

| 工作 | 实现、指标和取回入口 |
|---|---|
| R1 因果执行预测 | [50 条 CSV 清单与分组](../data_manifests/r1/) · [14 个拟合模型](r1/causal/omx_causal_weights.tar.xz) · [逐轨迹误差](r1/causal/per_trajectory_response.csv) |
| R1 官方 NeuralActuator | [发布权重评估](r1/OFFICIAL_RELEASE.md) · [从零训练状态](r1/OFFICIAL_TRAIN.md) · [第 500 次迭代的独立官方重评](r1/official_train_progress/epoch500/) · [对应中期权重](https://github.com/kaiwen123-yang/piper-arm-test/releases/download/round-01-20261203/r1-omx-scratch-interim-epoch500.pkl) |
| R2 官方视觉策略 | [正式 100 回合](r2/formal/episodes.csv) · [全部视频、轨迹、日志](https://github.com/kaiwen123-yang/piper-arm-test/releases/download/round-01-20261203/r2-pushcube-evidence.tar.gz) · [九个 checkpoint](https://github.com/kaiwen123-yang/piper-arm-test/releases/download/round-01-20261203/r2-pushcube-checkpoints.tar) · [哈希回执](r2/delivery_verification.json) |
| R3 公开真实数据 | [数据、方法和留出评估](r3/RESULTS.md) · [研究模型与日志](https://github.com/kaiwen123-yang/piper-arm-test/releases/download/round-01-20261203/r3-research-models.tar.gz) · [双外视原生模型、差量恢复与指标](https://github.com/kaiwen123-yang/piper-arm-test/releases/download/round-01-20261203/r3-native-exterior.tar.zst) |
| E1 仿真干预 | [560 个回合的结论](e1/RESULTS.md) · [逐文件 SHA-256](e1/public/files.csv) · [全部视频与轨迹](https://github.com/kaiwen123-yang/piper-arm-test/releases/download/round-01-20261203/e1-paired-episodes.tar.gz) |

D54 的 `piper-r1-official` 会在训练自然结束后依次评测三种权重。`piper-r1-archive` 将执行记录和五份权重打包，逐文件回读后写 `/root/autodl-tmp/piper-round01/runs/r1/terminal_archive/r1-omx-scratch-archive-index.json`。Windows 发布进程使用现有账户，在该回执出现后取回、对照服务端 SHA-256，并将真实终点评估追加到主报告及 GitHub main。工作站和 H 盘可用时可执行[发布脚本](../scripts/r1/publish_terminal.py)，参数为本机归档目录。未来提交号在完成后写入归档目录的 `r1-terminal-commit.txt`。
