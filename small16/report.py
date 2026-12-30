"""Publish aggregate metrics and channel evidence from one completed run."""
import argparse
import csv
import json
from pathlib import Path


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    metrics = json.loads((args.run / "metrics.json").read_text())
    scene = json.loads((args.run / "scene-reference.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    (args.output / "scene-reference.json").write_text(json.dumps(scene, indent=2) + "\n")
    with (args.output / "channel-evidence.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("model", "view", "stage", "channel_1_based", "concept", "train_r", "view_r"))
        for model, rows in metrics.items():
            for view, stages in rows["geometry_probes"].items():
                for stage, values in stages.items():
                    for i, channel in enumerate(values["channels"], 1):
                        writer.writerow((model, view, stage, i, channel["concept"], channel["train_r"], channel["test_r"]))
    report = [
        "# MAGICIAN 16 维局部编码实验", "",
        "自由学习组从相对坐标学习 16 维。预定义组以 16 个可以计算的几何量作为注意力输入。"
        "两组均用 8 个近邻、2 个头、每头 8 维 Q/K/V、每尺度 2 个编码块及 3 个尺度。"
        "Bridge 与 Pantheon 用于训练，另外两个场景的三个视点用于评估。真实实验采用 55 轮占据分数蒸馏。",
        "", "## 合成占据与真实教师一致性", "",
        "| 模型 | 合成独立真值 IoU | Neuschwanstein-0 翻转 | Neuschwanstein-1 翻转 | Eiffel-1 翻转 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, row in metrics.items():
        truth = percent(row["synthetic_truth"]["iou"])
        flips = [percent(row["real_teacher"][view]["flip"])
                 for view in ("neuschwanstein-0", "neuschwanstein-1", "eiffel-1")]
        report.append("| " + " | ".join([name, truth, *flips]) + " |")
    report.extend([
        "", "合成测试的标签来自球体和半空间的解析定义。真实教师一致性使用抽样后的代理查询，按 0.5 阈值计翻转。"
        "真实场景的视点覆盖范围与合成测试不同，因此分别报告。线性探针 R²、分数误差和近阈值子集见机器可读结果。",
        "", "## 整帧与独立深度参照", "",
        "| 场景 | 模型 | 查询数 | 整帧中位数 ms | 峰值显存 MiB | 表面召回 | 空域正确率 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, items in scene.items():
        for model, row in items.items():
            report.append(f"| {name} | {model} | {row['queries']} | {row['frame_p50_ms']:.1f} | "
                          f"{row['peak_mib']:.1f} | {percent(row['surface_recall'])} | "
                          f"{percent(row['free_specificity'])} |")
    report.extend([
        "", "整帧计时从已载入的深度帧开始，到占据场返回结束，含场景预处理和邻域计算。"
        "每组有 1 次预热和 3 次计时，采用 FP32。独立参照由未输入模型的相机位姿渲染深度而来。"
        "距可见深度不超过 0.35 场景单位为表面样本，比可见深度至少近 0.70 单位为可见空域样本。"
        "在遮挡后方的点及相互矛盾的射线标签不进入两项统计。",
        "", "## 逐维的可解释性证据", "",
        "原始几何特征在预定义组的编码前具有固定定义。其他位置先用训练场景选单通道候选概念，"
        "再记录留出视点的相关系数。单通道对应关系和联合线性探针分别保存在 CSV 与 JSON。"
        "交互图展示该查询中第一尺度的编码前后激活、两个编码块的注意力，以及第一块的权重连接。"
        "点击通道干预会屏蔽该尺度八个近邻的同一通道。",
        "", "| 模型 | 编码前跨视点相关的通道 | 编码后跨视点相关的通道 |",
        "| --- | ---: | ---: |",
    ])
    for name, row in metrics.items():
        views = list(row["geometry_probes"].values())
        stable = []
        for stage in ("input", "encoded"):
            stable.append(sum(
                all(abs(view[stage]["channels"][channel]["test_r"]) >= 0.5
                    and view[stage]["channels"][channel]["test_r"] * view[stage]["channels"][channel]["train_r"] > 0
                    for view in views)
                for channel in range(16)
            ))
        report.append(f"| {name} | {stable[0]}/16 | {stable[1]}/16 |")
    report.extend([
        "", "每一通道先在训练数据选一个候选概念。三个留出视点都满足绝对相关系数至少 0.5、方向与训练时一致，才计入表中。"
        "这项筛选衡量跨视点的相关性，遮蔽实验衡量对具体占据预测的影响。",
        "",
        "- [打开独立交互页](dashboard.html)",
        "- [通道证据表](channel-evidence.csv)",
        "- [真实回放与探针指标](metrics.json)",
        "- [整帧与深度参照详情](scene-reference.json)",
    ])
    (args.output / "report.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
