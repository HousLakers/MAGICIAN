# MAGICIAN 小模型训练实验

本分支从 MAGICIAN 的 `56dee74` 创建，实验代码位于独立克隆的 `small16/`。两种输入表示各使用三个尺度、每尺度两个编码块。每次取八个近邻，给每个点 16 维特征。每个注意力头有 8 维 Q/K/V。三个局部摘要通过适配层进入原占据头，整帧在占据场输出处结束。

## 查看结果

[实验报告](published/report.md) · [单文件交互页面](published/dashboard.html) · [逐维证据表](published/channel-evidence.csv)

下载交互 HTML 后可直接用浏览器打开。页面包含训练后小模型在留出点的记录。拖动点云、选择近邻及编码块，查看注意力和权重。切换编码前后并点击屏蔽，可查看同一个查询点的新分数。页面显示第一尺度的可视化。矩阵节点图突出选中节点的六条最大绝对权重连接。

## 复现

使用已有 MAGICIAN PyTorch/PyTorch3D 环境。运行前准备以下本地数据。

- `weights/macarons/trained_macarons.pth` 是训练好的第 42 轮教师权重。
- `data/small16-replay/<场景-视点>/queries.pt` 来自单视点采集脚本，所需视点为 `bridge-1`、`pantheon-0`、`neuschwanstein-0`、`neuschwanstein-1` 和 `eiffel-1`。训练视点为前两个。每个文件保存按原始网格归一化的观测点、代理点和视角球谐张量。
- 独立深度参照需要 `data/step4_e02_capture/neuschwanstein`、`data/Macarons++/eiffel` 及原 Macarons++ Neuschwanstein 的 `settings.json`，最后一项放在 `data/neuschwanstein-holdout-settings.json`。这些场景文件有各自的网格和纹理。
- 当已有回放文件时，使用它们可对齐本报告的场景和查询。其他视点也可以用 `single_view_optimization/capture.py` 采集后按相同格式替换。

```bash
python small16/run.py --output results/small16 --epochs 55
python small16/real_reference.py --output results/small16
python small16/report.py results/small16 small16/published
python small16/build_page.py results/small16/visuals.json small16/published/dashboard.html
```

训练 checkpoint、原网格、采样缓存和日志留在本地。使用 `--reuse-trained` 可以根据同一次训练的 checkpoint 和已有结果重建探针与交互数据。记录在分支中的报告、汇总 JSON、通道 CSV 和 HTML 可直接审阅。
