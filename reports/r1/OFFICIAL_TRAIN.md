# OMX 官方配置的从零训练

R1-A1 使用与发布权重评估相同的固定源码、50 条原始轨迹和公开 pick_place 配置。参数随机初始化，种子 0，batch 16，每次迭代更新一批轨迹窗口。配置上限为 100,000 次优化尝试，128/256/320 的窗口课程在 2,000/5,000 次迭代处改变。测试集每 100 次参与检查点选择与早停。原始停止条件逐轨迹检查四个臂轴 MAE <0.8°、夹爪 MAE <0.15 mm、适用条件下三轴平均力 MAE <0.25 N。公开程序打印的停止文字写作 forceZ，实际比较使用 `r["Force"]`。验证数组的初始化问题另有动态检查。[原始训练配置](../../configs/r1/official_pick_place.yaml) · [协议与闭包核验](OFFICIAL_RELEASE.md)

| 项 | 实际记录 |
|---|---|
| 场景与协议 | d54，`official_reproduction`，OMX pick_place 官方遥测条件回放 |
| 时间、进程 | 北京时间 2026-12-03 16:17:33 启动，tmux `piper-r1-official` |
| 源码、环境、目录 | 上游 `541a93aac4368e73883e86a51f31a7add6bde059`；项目初始 `79105ea`；`/root/autodl-tmp/piper-round01/runs/r1/official_train_01` |
| 实际命令 | `bash scripts/r1/run_sequence.sh 01` 顺次执行发布模型评估、原始 `bash scripts/train_pick_place.sh 0` 和最终多种选择的独立评估 |
| 选模与首轮资源 | 每 10 次用验证窗口评估，每 100 次对 test 中五条完整轨迹评估；公开 best_test 是四个臂关节平均到各任务后再取最大关节的 MAE 最小点。前 500 次附近观察到训练进程 4,910 MiB 显存 |
| 恢复语义 | raw/EMA、均值和标准差随权重一起保存；缺少优化器、RNG 和迭代状态。加载这些权重只能热启动 |
| 第一份独立冻结 | 预先选择官方周期 checkpoint 第 500 次迭代（原编号 0 起算，对应 501 行优化记录），从已关闭的写入文件复制后双端重算哈希。下面记录该时点的测量 |

[完整原始环境](../../configs/r1/environment_freeze.txt) · [训练与评估顺序](../../scripts/r1/run_sequence.sh) · [权重归档脚本](../../scripts/r1/snapshot_checkpoint.py)

## 训练中期的可复核证据

初次编译和优化后写出了 `best_train`；首次独立验证与第 100 次官方全轨测试又相继写出 `best_val` 与 `best_test`。曲线包含编号 0–300 的 301 行优化记录，底表共保留 11,097 个原始日志标量。左图每一步的训练值用淡色绘出，首个粗曲线是 15 批次的后向均值。右两图的官方 test 指标按五条轨迹平均，臂 MAE 再对四关节均分。水平线对应公开权重的 d54 实际评估。Optax 配置允许非有限梯度时跳过参数更新，原日志没有逐步的接受计数。[全部标量](official_train_progress/all_scalars.csv.gz) · [曲线底表](official_train_progress/training_curve.csv.gz) · [导出代码](../../scripts/r1/collect_training.py)

![从零训练早期的实际训练、验证与官方全轨测试曲线](official_train_progress/through_300.png)

对第 500 次周期权重独立从头回放五条测试录制的全部 3,850 步，得到 J1/J2/J3/J4 MAE 4.424/4.332/5.436/4.071°、单指夹爪 MAE 1.093 mm、全三轴力 MAE 0.1781 N、Fz MAE 0.4485 N。独立评估与训练器该次内部回放的四个臂关节差均 <0.00076°、夹爪差 <0.00049 mm。独立 GPU 评估耗时 22.68 s，五秒采样进程树峰值 670 MiB。该模型未满足原生早停指标。训练中期权重 SHA-256 为 `1adfc189a3689e39394afa54b167d71f0fb062bfbe39419036a59c25ac01af5f`，原始文件 11,567,807 bytes。[冻结回执](official_train_progress/epoch500/checkpoint_receipt.json) · [全量原始指标](official_train_progress/epoch500/pick_place_eval.json) · [五条完整预测与真值](official_train_progress/epoch500/full_rollouts.tar.xz) · [训练器内同次指标](official_train_progress/epoch500/training_evidence.json)
