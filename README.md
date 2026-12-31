# 量子 LDPC 译码：循环 MPT + CS8

[专业版技术报告（PDF）](output/pdf/recurrent_mpt_qec_technical_report.pdf) · [LaTeX 源稿](report/technical_report.tex) · [模型权重](checkpoints/) · [实验数据](results/figure_data/) · [电路与代码来源](THIRD_PARTY.md)

量子纠错电路给出一串带噪声的测量结果。不同的故障组合可能产生相同的读数，却对逻辑信息有不同影响。这个项目研究两个问题：**如何从多轮测量中选出更可靠的恢复？在给定硬件上，每秒能处理多少帧？**

我们在 BB72、BB144、HGP52、HGP65 和 HGP225 上分别训练并评估译码器。下文以逻辑块失败率衡量纠错能力。一次仿真帧中，只要有一个被跟踪的逻辑观测量恢复错误，该帧就算失败。

## 从测量到恢复

1. **共同故障连边**。一个电路故障可能同时触发多个探测器。按共享故障数量给探测器连边，按行归一化后聚合邻居特征。在 BB144 的 300 万样本消融中，加入连边使逻辑块失败率从 6.264% 降到 5.098%。
2. **循环 MPT**。每轮沿 Tanner 图的边做掩码交叉注意力更新，将隐状态传到下一轮。网络为每个可能的电路故障输出一个置信分数。
3. **受校验约束的恢复**。按置信度绝对值排序，先构造 OSD0 候选，再由 CS8 搜索和评分。候选必须满足观测到的综合征，最终用仿真中的逻辑标签评估是否恢复成功。

## 哪些条件下纠错更准？

### BB144 · 三模型集成与 Guided Frontier

两套 96 维模型（六块、八块）和一套 128 维六块模型各引导一次 CS8，三者的平均 logits 再引导一次。四路候选统一评分。每行使用同一批帧，Guided Frontier 关闭互补搜索。

| 电路噪声 p | 帧数 | 集成失败数（失败率） | Guided Frontier 失败数（失败率） |
|---:|---:|---:|---:|
| 0.003 | 1,000,000 | **109（0.0109%）** | 228（0.0228%） |
| 0.004 | 42,000 | **74（0.1762%）** | 107（0.2548%） |
| 0.005 | 42,000 | **589（1.4024%）** | 658（1.5667%） |
| 0.006 | 42,000 | 3,352（7.9810%） | **2,888（6.8762%）** |

在 p = 0.003 时，集成相对减少 **52.2%** 的失败。在 p = 0.006 时，Guided Frontier 更准。[查看四档配对计数](results/figure_data/bb144_ensemble_vs_gf.json)

### HGP225 · 单模型与 Tesseract short-beam

在 p = 0.0015 和 0.0025 下各测试 30,000 帧。MPT + CS8 分别失败 42 和 406 次，Tesseract short-beam 分别失败 65 和 676 次，相对降幅为 **35.4%** 和 **39.9%**。[逐帧结果与检验](results/hgp225_paired/README.md)

## 速度与精度如何取舍？

![六块路径旁路两个灰色模块，八块路径启用全部模块](report/depth31.svg)

- **切换深度**。冻结 96 维六块模型，在两处插入可旁路的残差块，只训练新增参数。BB144 在 p = 0.005 的 42,000 帧上，启用八块后失败数由 850 降至 805。独立测速中，切回六块时吞吐从 576.3 提升到 736.6 帧/秒。
- **单模型吞吐**。在 RTX 5070 + Ryzen 9 9950X 上，128 维六块、8,000 万样本检查点以批量 256 和 BF16 残差达到 **2,554.3 帧/秒**，含 CS8。相同 61,440 帧上，快速版失败 1,260 次，参考版失败 1,256 次。这个速度是批量吞吐，不代表单帧延迟或集成速度。

[BB72 单帧延迟](report/bb72_accuracy_latency.pdf) · [BB72 并行吞吐](report/bb72_accuracy_throughput.pdf) · [BB144 并行吞吐（96 维六块）](report/bb144_accuracy_throughput.pdf)

## 仓库提供的模型

下列 BB 权重均为 **96 维单模型**。BB72 使用六轮测量、四块 MPT，BB144 使用十二轮测量、六块 MPT。下表使用各自的存档窗口，与上面的集成实验分开统计。仓库提供五种码的基础权重，未包含八块微调版、128 维版及其加速内核。仅运行下方命令不能复现集成或峰值吞吐。

| 模型 | 训练样本 | 测试逻辑块失败率，p=0.005 |
| --- | ---: | ---: |
| [BB72](checkpoints/bb72_r6.pt) | 4000 万 | 7.244%（3,622 / 50,000） |
| [BB144](checkpoints/bb144.pt) | 1 亿 | 2.042%（886 / 43,379） |

- [BB144 四档噪声同帧对照](results/figure_data/bb144_100m_report.json)
- [电路和上游代码来源](THIRD_PARTY.md)

### 运行 BB 基础模型

在仓库根目录运行。CUDA 评估使用 BF16，与报告中的准确率评估口径一致。CPU 使用 FP32，小批次可用于安装检查。

```bash
python -m pip install -e .
python scripts/fetch_upstream.py
qec-mpt evaluate --code bb72_r6 --device cuda
qec-mpt evaluate --code bb144 --device cuda
```

默认评估仓库内的 3,000 个存档窗口（从零基下标 5000 开始）。BB72 表中结果使用 `--start 0 --shots 50000`。BB144 表中结果来自报告用于和 Tesseract 对比的 43,379 个同帧窗口，完整计数见上方链接。换噪声强度时可使用 `--dataset fresh --noise 0.004` 重新采样。

### HGP 模型

| 权重 | 训练样本 | 带噪测量轮数 |
| --- | ---: | ---: |
| [HGP52](checkpoints/hgp52.pt) | 2000 万 | 4 |
| [HGP65](checkpoints/hgp65.pt) | 2000 万 | 4 |
| [HGP225](checkpoints/hgp225.pt) | 500 万 | 12 |

[HGP52 与 HGP65 四档噪声对照](results/figure_data/hgp_noise_sweep.json) · [HGP225 四档同帧对照](results/figure_data/hgp225_noise_sweep.json) · [逐帧标记与复现说明](results/hgp225_paired/README.md)

```bash
qec-mpt evaluate --code hgp65 --device cuda --dataset fresh --noise 0.001 --shots 30000 --seed 401134
```

## 重建实验图与技术报告

```bash
python scripts/figures/generate.py
python scripts/build_report_pdf.py
```

第一条命令从 [实验记录](results/figure_data/README.md) 生成 PDF、SVG 和 600 DPI PNG，输出到 [report/figures/paper](report/figures/paper)。第二条命令用 XeLaTeX 将矢量图编入技术报告。作图样式和算法标记集中在 [scripts/figures](scripts/figures)。
