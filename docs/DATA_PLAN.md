# 公开数据与统一记录计划

前轮详细审查见 [36项目录](../references/DATASET_CATALOG.md) 与 [审计JSON](../data_manifests/public_dataset_audit_20261203.json)。它们记录2026-12-03之前的核验，不表示本仓库已经下载全量数据或开始训练。

## 1. 数据职责

| 资源 | 用途 | 不承担的结论 |
|---|---|---|
| NAD | 命令/遥测与执行响应；官方执行器方法复现 | 未同步视频下的完整视觉模型；直接迁移Piper参数 |
| DROID raw | 真实图像、命令、状态与部分遥测的交互建模 | 受控质量/摩擦因子实验；离线闭环成功率 |
| DROID调试RLDS | 小规模读取、官方策略管线与方法开发 | 代表整套数据分布或论文全部规模 |
| ManiSkill公开演示 | 名义任务、策略学习与状态原型 | 已经覆盖所有所需物理组合、失败与恢复 |
| 新生成ManiSkill交互 | 同系统下完整命令/反馈、物理条件、闭环干预 | 已有公开轨迹的原样使用；真实Piper证据 |
| FMB | 后续接触/装配与腕RGB-D | 独立实测FT真值、已确认连续质量/摩擦标签 |

REASSEMBLE、RH20T等作为接触与失败辅助；PhysProbe当前Drawer动作缺失不能靠Parquet清洗恢复；RoboTwin-Phys等未确认可下载资源不进入首轮硬依赖。

## 2. 最小manifest

每条原始episode至少记录：source、source_version、source_url、content_hash、原始episode_id、采集/场景/对象分组、机器人/控制器、数据来源类别、模态、动作含义、坐标/单位、频率/时间戳、成功标签定义、缺失情况、许可来源、预处理版本和split。

data_origin分public_recording、public_sim_demo、replayed_render、new_sim_interaction、existing_real_recording、new_real_recording。来源类别不能因转换格式改变。

缺失字段保留null/掩码与原因。未知力不写0；NAD的缺失标记不当物理数值；电流/effort不自动改名为校准力矩。

## 3. 推荐内部transition结构

```text
episode_id, source_episode_id, step, source_timestamps, clock_domains
observation_available: wrist_rgb, optional_depth, available_proprio, validity_masks
command: raw_value, semantic_type, controller_id, units, frame, issued_at
response: measured_robot_state, object_observation_or_pseudolabel, timestamps
labels_privileged: optional_sim_state, physical_config, force_label_and_source
termination: terminated, truncated, success, annotation_source
provenance: source_version, preprocessing_commit, split_group, hash
```

这是一份字段合同，不要求每个真实数据集都具有全部字段。缺失程度决定可做实验，不通过补零制造完备性。

## 4. 预处理顺序

取得合法数据→核对版本和哈希→动作/时间/单位核验→整轨迹去重与分组→生成split清单→仅用train计算统计→切窗口→建立可用信息与监督目标→导出训练格式。

不要把不同控制器的动作仅凭维数统一。末端增量、绝对位姿、速度、主臂状态和下一帧实测状态分别保留语义；必要时设计明确适配器，并验证映射。

## 5. 腕摄与深度

主要部署条件是单腕相机。腕摄随机器人运动，视觉中的物体位移与相机自运动耦合，需要结合实际机器人状态、手眼关系和观测可用性处理。未知标定或遮挡不能靠坐标公式补回。

Piper相机历史型号为Orbbec DaBai DC1；实际使用的RGB/depth接口、深度单位、对齐和标定在H1前重新确认。不能把记忆中的状态当成当前已验证硬件。

真实数据额外相机/力可作为监督或诊断，部署模型输入应单独列出。图像追踪产生的对象状态称伪标签，附质量检查。

## 6. 下载与存储

首批NAD数值文件、DROID官方调试集、ManiSkill匹配演示；按任务和模态扩大。公开演示渲染产生的数据与新物理交互分开保存。不要因为显存大就下载TB级全集。

原始数据和大模型不进入普通Git；GitHub保留清单、来源、哈希、适配代码、指标和必要可分享视频。遵守每个发布物的具体许可，不将代码许可证自动套到数据和资产。

