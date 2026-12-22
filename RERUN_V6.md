# V6 代码整改与重跑说明

原始 `runs/` 和原始报告是历史探索性结果，未修改。新的结果放在 `runs_v6/`。本文优先使用原有 1000 隐层 MLP、15 epochs、batch 128、Adam 0.001、固定验证划分 seed 0、T=2，避免同时改变网络规模。没有要求训练大型网络。Radeon 780M 的 ROCm PyTorch 使用 `--device cuda`（与 NVIDIA 一样）；应确认原有环境的 torch.cuda.is_available() 为 True。数据加载仍为离线模式，MNIST/CIFAR-10 必须已下载，设置 `SNN_DATA_ROOT` 指向包含 MNIST / cifar-10-batches-py 的目录。不要因为安装 requirements 而覆盖已可工作的 ROCm torch。

## 0. 验证代码

在本目录运行：

```bash
python test_v6.py
python v5_neuron.py
python model.py
python ann_activation.py --check
python train.py --dry-run --device cuda --T 2 --f-shape sigmoid
```

测试只涉及人工数据。`test_v6.py` 中一个极小合成数据训练循环验证保存和优化器；不训练真实数据集。

## 1. 首先重跑裁剪因果实验（5 次）

```bash
python rerun_v6.py --phase clip
python rerun_v6.py --phase clip --execute
```

第一条只打印命令；第二条才运行。默认 seed=0。5 组均为 MNIST、T=2、zero reset、linear f(z)=1+min(z,c)，只改变 cap、jump rule 和 cap derivative：

| 名称 | cap | jump | 幅度导数 |
|---|---|---|---|
| linear_legacy_cap1 | 1 | (1+min(z,1)) phi | exact |
| linear_legacy_uncapped | inf | (1+z) phi | exact |
| linear_f0_cap1 | 1 | phi | exact |
| linear_f0_uncapped | inf | phi | exact |
| linear_f0_cap1_ste | 1 | phi | STE |

前四组形成 2x2 对照，最后一组检验裁剪导数关断的作用。旧版 59.48% 对比 98.10% 不足以证明硬裁剪单独导致失败；不要预设结果。如果旧版重现不一致，检查浮点误差、数据顺序和设备。可使用 `--no-cache-direct` 手工运行以排除缓存影响。

## 2. 核心对照（7 次）

```bash
python rerun_v6.py --phase control --execute
```

- binary / sigmoid × zero / subtract reset，4 组（binary 与 sigmoid 都用 charge 读出，binary 时与 count 等价）。
- sigmoid zero reset，branch / gate / sig 3 组；full 已在前四组中。

## 3. 修复后需要重跑的 Tanh（2 次）

```bash
python rerun_v6.py --phase repair --execute
```

- Tanh + 0.5 SNN，T=2。
- ANN H(z)(0.5+tanh(z)) full，原同拓扑 ANN、无输出 gate、threshold=0，修复 f(0)=0.5 后重测旧 98.26% 记录。严格 T=1 ANN 对照已通过单元测试；若需要另行训练，可用 `python ann_activation.py --act hhtanh_full --out-gate --threshold 1 --device cuda --json-out runs_v6/ann_t1_equivalent.json`。这不是必须的额外训练。

上述三阶段共14次，或使用：

```bash
python rerun_v6.py --phase core --execute
```

该命令会跳过已完成且关键设置一致的运行。未完成的目录不会覆盖；失败原因写入 `runs_v6/standard/logs/`，用 `--tag retry1` 重试。查看每组 `summary.json` 的 `best_val_acc`、`test_acc`、`test_metrics`；比较精度用固定验证集而非反复选 test。`config.json` 保存训练设置和源码 SHA256。ANN 的 summary 包含设置及源码哈希，模型保存在 summary.pt。

## 4. 多 seed（先观察 seed 0，再确认关键结论）

```bash
python rerun_v6.py --phase core --seeds 1 2 --execute
```

或者只选择相应 case（例如 `--phase clip --only linear_f0_cap1 linear_f0_uncapped linear_f0_cap1_ste --seeds 1 2`）。固定 split seed=0，模型及 loader seed 随重复试验变化；报告均值、标准差、失败次数，不能删除失败 seed。正式论文关键对照建议 5 seeds（0..4）。按历史 780M T=2 SNN 约 200s/run 估算，14次约 45–50 分钟，42次约 2.3小时；只是粗略估算，检查和缓存改动、数据加载、ANN 的耗时都会影响。若改 hidden=256，必须在独立 tag 下全部比较，不能直接与历史1000宽度混合。

## 5. 选择性追加（不是现在必须运行）

```bash
python rerun_v6.py --phase square --execute   # 2组，检查发散
python rerun_v6.py --phase jump --execute     # 5组，阈值跳变 b 扫描
python rerun_v6.py --phase cifar --execute    # 4组，固定 subtract reset，统一扫描 scale=0.3/0.5
python rerun_v6.py --phase latency --execute  # 6组，T=1/4/25，T=2复用 control
```

先用验证集结果决定后续扩大哪些实验；不以测试集选 scale。零偏置死亡需另加初始化/阈值对照才能得出更一般的结论。Square 失败时保留日志和 metrics，不产生虚假的最终 summary，runner 会报告失败；不是硬件或脚本必然有错。上述可选计划不包括深层网络、量化或真实时序数据，这些属于后续论文工作。

## 6. 不需重新训练的项目

如果本地仍有旧 best.pt，可用新代码重算幅度及事件统计和性能（保持旧前向配置）：

```bash
python eval.py --ckpt runs/v5_sigf_full_T2/best.pt --device cuda
python bench_dataset.py --dataset mnist --device cuda --runs "LIF=runs/lif_T2" "v5=runs/v5_sigf_full_T2" --json-out runs_v6/bench_old_ckpt.json
```

旧 checkpoint 若不存在则必须重训才能精确重算。新版 dense MAC 与理想 sparse event ops 单独报告；并不是能耗测量。性能对比必须使用同一设备、同一推理协议。新代码默认缓存 direct 第一层且关闭 autograd，因此不能直接把新旧运行时间作为神经元算法加速的证据。Bench 代码中旧 `samples_per_s` 字段实际上是 calls/s，batch throughput 请用 batch / latency。

## 7. 实现选择与局限

- 旧 checkpoint 缺少新字段时保留旧 jump rule 和 normalization floor；原有默认复位规则仍按 neuron 类型选择，必须显式 `--reset` 来进行公平对照。
- 默认 `logit_reduce=sum`、`spike_norm=none`；开启归一化时默认分母下限改为1，限制全静默的局部梯度放大，但改变了低幅度区的归一化行为。可用 `--norm-floor 1e-6` 复现旧归一化；不是数学上完全相同的算法。
- 旧 count readout 保留幅度 STE 的反向定义，未假装它是 gate surrogate。统计分离实际非零事件与阈值触发次数；`mean_amplitude` 为相对 f(0) 的平均超额幅度，`mean_spike_value` 和新 `mean_event_amplitude` 为真实平均脉冲值。旧文件字段语义可能不同。
- 当前只实现现有两层 MLP，不添加大型模型或新论文算法；尚未完成 GPU 性能或真实数据集验证。数值检查会引入额外开销，实际缓存加速需测量。
- 原有探索性脚本仍保留，不作为 v6 正式实验入口。旧 markdown 报告保留原文作为历史记录，其中结论应结合本说明重新审视。
