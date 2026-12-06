# 论文绘图数据与实验协议

从项目根目录运行 `python scripts/figures/generate.py`。可用 `--data-dir` 和 `--output-dir` 指定独立的数据快照与图件目录。重新生成只需要 Python、NumPy、SciPy 和 Matplotlib。

| 数据路径 | 来源 | 用途 |
| --- | --- | --- |
| `sweep/<code>_<p>/progress.json` | 工作区 `tmp/bb_noise_1000` 同名文件的原样副本，由 `final_bb_noise_1000.py` 记录 | BB72（6 轮）和 BB144（12 轮）在四档噪声下的五种解码器对照 |
| `edges/{none,unified,typed}/` | 工作区 `ai for qec/bb_recurrent_graph` 下 `bb144_width96_depth6_3m`、`bb144_width96_depth6_fault_neighbor_3m` 和 `bb144_width96_depth6_typed_neighbor_3m` 的 `early_results.json` 与 `history.json` | 连边消融的原始失败计数和验证日志 |
| `recurrence_ablation.json` | 同一工作区下 `bb144_width96_depth6_fault_neighbor_no_recurrence_3m_ascend/recurrence_ablation.json` | 循环消融及配对计数 |
| `validation_history.json` | 工作区 `output/bb_validation_loss_history.json` 的原样副本，由 `plot_bb_report_validation_loss.py` 从 BB72 训练日志和 BB144 续训检查点导出，并核对 Ascend 日志 | 按原样绘制每次验证的读数，BB144 在 300 万、1000 万及 1850 万样本处分段 |
| `bb144_100m_report.json` | 1 亿样本检查点对报告存档逐批重放所得的失败计数 | BB144 逐档同帧比较 |
| `bb144_100m_validation.json` | Ascend 910 续训日志的 400 条逐次验证记录 | 补齐 BB144 训练损失曲线至 1 亿样本 |
| `bb144_100m_reweight.json` | 对 1 亿样本版在源噪声的前 500 万帧做重加权的结果 | 低噪声探索性估计及有效样本量 |
| `hgp_noise_sweep.json` | HGP52、HGP65 的 2000 万样本权重。同点同帧对照，记录各点分母、失败计数和配对检验 | HGP 双面板失败率曲线 |
| `bb144_100m_all_decoder_prefix.json` | 1 亿样本权重及四种基线的逐帧存档，在每个噪声点截取五种解码器均完成的共同前缀 | BB144 主图 |
| `bb_confidence_retention.json` | 最终 BB 权重在 p=0.005 下各 5000 帧，按每帧绝对 LLR 排序累计的故障硬判决错误计数 | 高置信度故障位诊断 |
| `bb_hgp_decoder_tradeoff.json` | RTX 5070 与 Ryzen 9 9950X 的同帧本地端到端计时及失败计数 | BB144 与 HGP52 的速度–准确率对照 |
| `hgp225_noise_sweep.json` | [HGP225 逐帧标记与批次清单](../hgp225_paired/README.md) | 四档同帧失败率曲线与配对统计 |

### 区间与图注

- 噪声扫描以第 \(r=1000\) 次逻辑块失败所在帧 \(N\) 停止，点估计为 \(r/N\)。假设各仿真窗口独立，将 \(N-r\) 视为负二项变量。记 \(Q(u;a,b)\) 为 Beta 分布的分位数，则双侧 95% 区间为 \([Q(0.025;r,N-r+1), Q(0.975;r,N-r)]\)，在 \(N=r\) 时上界取 1。
- 消融条件为 BB144、12 轮、\(p=0.005\)、300 万训练样本。每组测试同一批 50,000 个窗口，误差棒采用固定样本量的 Clopper–Pearson 区间。区间描述各组失败率。配对差异应依据共同测试帧的联合结果。
- BB144 主图中的两种解码器在每个噪声点使用相同的存档前缀，其长度由 Tesseract short-beam 的原停止规则决定。图中展示经验失败率。
- 示意图里的三行三列 DEM 和读数序列用于解释计算。完整 DEM 每帧取 \(n\) 行，边矩阵、嵌入和投影分别为 \(n\times n\)、\(n\times96\) 和 \(96\times96\)。

### 更新与版式

新增同协议的噪声点时，把完整的 `progress.json` 放入以编码和噪声命名的子目录并重新运行。每种解码器都达到停止条件的点才会显示。未完成的噪声点留空，相邻分段不会跨过它连线。训练日志保留原始次序，跨验证平台的读数分段显示。若引入新的训练阶段或采样协议，需要在绘图脚本中相应登记。

图件使用 89 或 183 mm 画布和 Okabe–Ito 配色。PDF 内嵌 TrueType 字体，SVG 保留文字节点，PNG 按 600 DPI 导出。技术报告用版心宽度嵌图，投稿可直接使用固定尺寸的原始图件。

版式参考 [Nature 科研作图指南](https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/)、[Quantum 作者须知](https://quantum-journal.org/instructions/authors/) 与 [Physical Review 体例](https://journals.aps.org/files/styleguide-pr.pdf)。固定失败数的区间参考 [逆抽样下的区间估计](https://www.sciencedirect.com/science/article/abs/pii/S0167947309002564)。
