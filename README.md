# 循环 MPT＋CS8 的 BB 码量子纠错解码

本仓库提供 BB72（6 轮，4 块 MPT）与 BB144（12 轮，6 块 MPT）的最终模型。两者均使用 96 维隐变量、共同故障连边，以及按绝对 LLR 排序的混合评分 CS8。

| 模型 | 训练样本 | 测试逻辑块失败率，p=0.005 |
| --- | ---: | ---: |
| [BB72](checkpoints/bb72_r6.pt) | 4000 万 | 7.244%（3,622 / 50,000） |
| [BB144](checkpoints/bb144.pt) | 1 亿 | 2.042%（886 / 43,379） |

- [技术报告 PDF](output/pdf/recurrent_mpt_qec_technical_report.pdf)
- [BB144 四档噪声同帧对照](results/figure_data/bb144_100m_report.json)
- [电路和上游代码来源](THIRD_PARTY.md)

## 复现

在仓库根目录运行。CUDA 评估使用 BF16，与报告中的准确率评估口径一致。CPU 使用 FP32，小批次可用于安装检查。

```bash
python -m pip install -e .
python scripts/fetch_upstream.py
qec-mpt evaluate --code bb72_r6 --device cuda
qec-mpt evaluate --code bb144 --device cuda
```

默认评估仓库内的 3,000 个存档窗口（从零基下标 5000 开始）。BB72 表中结果使用 `--start 0 --shots 50000`。BB144 表中结果来自报告用于和 Tesseract 对比的 43,379 个同帧窗口，完整计数见上方链接。换噪声强度时可使用 `--dataset fresh --noise 0.004` 重新采样。

## HGP 模型

| 权重 | 训练样本 | 带噪测量轮数 |
| --- | ---: | ---: |
| [HGP52](checkpoints/hgp52.pt) | 2000 万 | 4 |
| [HGP65](checkpoints/hgp65.pt) | 2000 万 | 4 |
| [HGP225](checkpoints/hgp225.pt) | 500 万 | 12 |

[HGP52 与 HGP65 四档噪声对照](results/figure_data/hgp_noise_sweep.json) · [HGP225 四档同帧对照](results/figure_data/hgp225_noise_sweep.json) · [逐帧标记与复现说明](results/hgp225_paired/README.md)

```bash
qec-mpt evaluate --code hgp65 --device cuda --dataset fresh --noise 0.001 --shots 30000 --seed 401134
```

## 重建论文图与技术报告

```bash
python scripts/figures/generate.py
python scripts/build_report_pdf.py
```

第一条命令从 [实验记录](results/figure_data/README.md) 生成 PDF、SVG 和 600 DPI PNG，输出到 [report/figures/paper](report/figures/paper)。第二条命令用 XeLaTeX 将矢量图编入技术报告。作图样式和算法标记集中在 [scripts/figures](scripts/figures)。
