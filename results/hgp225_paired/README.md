# HGP225 同帧评测

本目录记录 MPT＋CS8 和 Tesseract short-beam 在同一批 HGP225 测试帧上的结果。四档噪声的汇总、配对计数和检验结果见 [hgp225_noise_sweep.json](../figure_data/hgp225_noise_sweep.json)。

- `failure_flags.npz` 按批次保存布尔数组。一行对应一帧，三列依次为 MPT＋CS8 失败、Tesseract 失败、Tesseract 运行错误。运行错误计为 Tesseract 失败，本次各批均未出现。
- `manifest.json` 记录数组键、噪声率、随机种子、帧数、Tesseract 版本和预设。
- 每批固定生成 10,000 帧。0.0010 和 0.0020 各一批，0.0015 和 0.0025 各三批。网络权重为 [HGP225 500 万样本版](../../checkpoints/hgp225.pt)。

## 核对配对统计

从仓库根目录运行：

```bash
python scripts/verify_hgp225_pairs.py
```

脚本从逐帧标记重算四种联合计数及双侧精确 McNemar 检验。图表用 `python scripts/figures/generate.py` 重建。

## 重跑 MPT＋CS8

安装项目并运行 `python scripts/fetch_upstream.py` 后，例如：

```bash
qec-mpt evaluate --code hgp225 --device cuda --dataset fresh --noise 0.0015 --shots 10000 --seed 401135
qec-mpt evaluate --code hgp225 --device cuda --dataset fresh --noise 0.0025 --shots 10000 --seed 401135
```

另外两批使用种子 401136 和 401137。CUDA 运行使用 BF16 自动混合精度。电路见 [assets/hgp225](../../assets/hgp225)。精确复核已发表计数时，使用本目录保存的逐帧标记。
