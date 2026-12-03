# 固定上游与证据索引

核验截止2026-12-03。主仓库commit固定不自动固定pip传递依赖、数据版本或torch.hub下载模型；P0需补齐实际运行锁定。机器可读版本见[upstream_lock.json](../configs/upstream_lock.json)。

| 对象 | 固定提交 | 本轮已核内容 | 主要入口 |
|---|---|---|---|
| NeuralActuator | `541a93aac4368e73883e86a51f31a7add6bde059` | README、OMX训练/评价/loader、网络与pick_place/weight_all配置；发布权重元数据 | [官方目录](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator) |
| ManiSkill | `62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3` | PPO、DP、PushCube、Panda、demo下载/回放和评估相关源码 | [官方仓库](https://github.com/haosulab/ManiSkill/tree/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3) |
| DROID平台 | `33ae6a67274f36d2e29525b86f23a56616ef43a7` | 官方平台说明；前轮数据schema与raw样本另见审计 | [官方仓库](https://github.com/droid-dataset/droid/tree/33ae6a67274f36d2e29525b86f23a56616ef43a7) |
| DROID策略 | `9a29c832b4c81bf38401111f5e4cdddaca217581` | README、配置生成器、独立loader、动作/观测转换 | [官方仓库](https://github.com/droid-dataset/droid_policy_learning/tree/9a29c832b4c81bf38401111f5e4cdddaca217581) |
| Octo依赖 | `85b83fc19657ab407a7f56558a5384ae56fe453b` | DROID官方README指定；本次未安装或完整审计该依赖 | [指定版本](https://github.com/octo-models/octo/tree/85b83fc19657ab407a7f56558a5384ae56fe453b) |
| Diffusion Policy原始仓库 | `5ba07ac6661db573af695b419a7947ecb704690f` | README、官方训练与评估接口；R2实际使用ManiSkill移植 | [官方仓库](https://github.com/real-stanford/diffusion_policy/tree/5ba07ac6661db573af695b419a7947ecb704690f) |
| DINO-WM | `0a9492fa12044b852ae9e001cc74604b79c8bb0c` | 训练、数据、模型、MPC/CEM、评价代码；OSF元数据和权重包目录/配置小范围读取 | [作者仓库](https://github.com/gaoyuezhou/dino_wm/tree/0a9492fa12044b852ae9e001cc74604b79c8bb0c) |

## 论文与方法文档

- NeuralActuator（RSS 2026）：<https://roboticsproceedings.org/rss22/p159.html>；[官方项目](https://people.csail.mit.edu/frankzydou/projects/NeuralActuator/index.html)。
- Diffusion Policy：<https://arxiv.org/abs/2303.04137>；[官方项目](https://diffusion-policy.cs.columbia.edu/)。
- DROID：<https://arxiv.org/abs/2403.12945>；[数据文档](https://droid-dataset.github.io/droid/the-droid-dataset)。
- ManiSkill：<https://maniskill.readthedocs.io/en/latest/>；运行版本以上表代码为准，latest文档可能更新。
- DINO-WM：<https://arxiv.org/abs/2411.04983>；[官方项目](https://dino-wm.github.io/)。
- FMB：<https://arxiv.org/abs/2401.08553>；[数据字段](https://functional-manipulation-benchmark.github.io/dataset/)。

## 核验层级

`source_verified`：实际读到官方方法/配置/源码；不等于运行成功。

`artifact_verified`：已核资产的具体元数据或实际字节。若仅列目录/Range读取，应写清范围；不能据此宣称整个checkpoint已校验或可加载。

`execution_verified`：只有完成实际训练/评价且有日志、配置和产物后使用。本次初始化没有这一级结果。

## 审计与引用边界

源码问题的运行影响仍需实验验证。本项目不会仅凭静态发现否定整篇论文；也不会忽略明确协议差异，直接将其结果用于无偏研究结论。

方法研究前需要继续核对最接近的在线适应、模型辅助策略与物理辨识工作。初始源码列表用于可执行起点，并不代表已完成最终创新性检索。

