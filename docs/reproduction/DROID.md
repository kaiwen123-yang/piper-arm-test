# DROID官方管线与单腕变体核对

核对日期2026-12-03。已读取官方README、配置生成器、独立dataloader和rlds_utils源码；本轮未运行训练或下载新的DROID原始轨迹。前轮样本审查另见data_manifests。

## 固定来源

- 数据/平台仓库：<https://github.com/droid-dataset/droid/tree/33ae6a67274f36d2e29525b86f23a56616ef43a7>
- 官方策略仓库：<https://github.com/droid-dataset/droid_policy_learning/tree/9a29c832b4c81bf38401111f5e4cdddaca217581>
- [README](https://github.com/droid-dataset/droid_policy_learning/blob/9a29c832b4c81bf38401111f5e4cdddaca217581/README.md)
- [配置生成器](https://github.com/droid-dataset/droid_policy_learning/blob/9a29c832b4c81bf38401111f5e4cdddaca217581/robomimic/scripts/config_gen/droid_runs_language_conditioned_rlds.py)
- [dataloader](https://github.com/droid-dataset/droid_policy_learning/blob/9a29c832b4c81bf38401111f5e4cdddaca217581/examples/droid_dataloader.py)
- [动作与观测转换](https://github.com/droid-dataset/droid_policy_learning/blob/9a29c832b4c81bf38401111f5e4cdddaca217581/robomimic/utils/rlds_utils.py)
- 数据文档：<https://droid-dataset.github.io/droid/the-droid-dataset>

## 1. 官方实现实际做什么

这是基于robomimic的策略学习实现，核心为Diffusion Policy。它不是DROID官方世界模型。README给出Python3.10环境与Octo提交85b83fc19657ab407a7f56558a5384ae56fe453b；在当前GPU实际验证依赖兼容，保留补丁。

默认配置使用两路外部相机。数据变换把action_dict.cartesian_position的前三维位置与后三维欧拉角转为3D位置+6D旋转，再加夹爪命令，共10维绝对动作。不能把这个向量当作Piper7维关节命令。

默认状态为cartesian_position和gripper_position，dataloader过滤成功轨迹、跳过未标语言轨迹。原始raw的力矩和细致时间戳并不因使用官方策略loader就自动进入模型。

## 2. 真实时间窗

独立dataloader采用window_size=2和future_action_window_size=15；robomimic_transform返回actions=trajectory['action'][1:]。这需要结合Octo窗口语义理解，不仅凭切片判错，也不能不核对就迁移成一步动力学对。

构造明确的观测时刻、候选命令和未来监督目标；若进行自建前向模型学习，重新核对step时间关系，并保存原始索引。

## 3. 官方入口与需填值

官方README列出两个下载入口：gs://gresearch/robotics/droid_100（约2GB调试子集）与gs://gresearch/robotics/droid（完整RLDS约1.7TB）；raw为gs://gresearch/robotics/droid_raw。下载只针对本项目需要的部分。

训练配置入口为robomimic/scripts/config_gen/droid_runs_language_conditioned_rlds.py。填写DATA_PATH、EXP_LOG_PATH与EXP_NAMES后生成实际训练命令，保存生成JSON和命令。不要把模板中的空路径或示例占位符当成已可执行脚本。

核对TFDS实际builder名称，不因目录叫droid_100就直接改成同名builder。修改采样预算、buffer、线程和相机均在差异表中登记。

## 4. 单腕变体不是只改一行相机名

源码中的DROID_TO_RLDS_OBS_KEY_MAP只映射两路外部相机，robomimic_transform也返回固定外部相机键。单腕变体需要把source键、转换后键、shape/meta、配置生成器和实际图像验证一起调整。

先确认取得的RLDS/raw确有对应hand camera，再设置明确wrist键，避免把腕图像偷偷塞进一个叫exterior的键而丢失观测语义。官方双外视结果与单腕结果分别报告。

## 5. 资源与运行注意

配置生成器默认100000 epochs、500000 shuffle buffer、batch128、多处48线程和200并行调用。这是公开模板中的设置，不代表首轮必须照搬全部规模；100回合试验须另注册训练预算，并明确为管线/方法试验而非论文规模复现。

官方dataloader对TensorFlow调用set_visible_devices([], 'GPU')，数据管线主要在CPU。保留合理的GPU隔离方式，按120GB主存与其他任务真实占用调线程和buffer；不把资源耗尽误判为算法问题。

若非必要，不启用需要新账户凭据的外部日志服务；保存本地可追溯日志并按本项目要求推送指标。不得把API密钥写进仓库。

## 6. 第一轮产物

100回合调试读取、有限raw核验、相机与命令语义报告、一次固定预算学习与留出评估、配置/日志/模型索引。需要自建未来响应模型时，作为research_protocol独立记录。

没有真实DROID机器人或等价交互环境时，不报告基于离线文件推算的闭环成功率。真实闭环先由ManiSkill承担，后续由Piper承担迁移验证。

