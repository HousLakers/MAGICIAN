"""Compare exact scene-field optimization and refit the pruned occupancy head."""
import argparse
import json
import statistics
import time
from pathlib import Path

from overnight import Queue


ENTRY = (
    ("data/step4_e02_capture", "neuschwanstein", 0),
    ("data/Macarons++", "neuschwanstein", 1),
    ("data/Macarons++", "bridge", 1),
    ("data/Macarons++", "pantheon", 0),
    ("data/Macarons++", "eiffel", 1),
)
REFERENCE = "262cd67"


def run_fields(queue):
    rows = []
    for dataset, scene, view in ENTRY:
        for impl, extra in (
            ("original", ["--field-reference", REFERENCE, "--run-reference"]),
            ("optimized", ["--field-reference", REFERENCE]),
            ("optimized-sdpa", ["--mode", "sdpa"]),
        ):
            output = queue.directory / f"{scene}-{view}-{impl}"
            result = output / "frame_baseline.json"
            success = queue.run(f"{scene}-{view}-{impl}", "capture.py", [
                "--dataset", dataset, "--scene", scene, "--view", view, "--output", output,
                "--repeats", 15, "--skip-record", *extra,
            ], result, timeout=480)
            if not success:
                continue
            data = json.loads(result.read_text())
            repeats = data["timed_repeats"]
            rows.append({
                "scene": scene, "view": view, "implementation": impl,
                "frame_ms": statistics.median(x["frame_ms"] for x in repeats),
                "field_ms": statistics.median(x["field_ms"] for x in repeats),
                "peak_mib": max(x["peak_allocated_bytes"] for x in repeats) / (1024 * 1024),
                "queries": repeats[0]["network_queries"],
                "bitwise_checks_passed": len(data["reference_checks"]),
            })
            (queue.directory / "field_ab.json").write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def write_report(queue, rows, quality):
    report = [
        "# 单视点占据预测续跑结果",
        "",
        "每个结果均来自单帧深度到占据场，不包含高斯渲染或轨迹规划。表中报告 15 次热运行的中位数。",
        "",
        "| 场景与视点 | 实现 | 整帧 ms | 占据场阶段 ms | 峰值 MiB | 网络查询 | 逐位一致检查通过数 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        report.append(
            f"| {row['scene']}-{row['view']} | {row['implementation']} | {row['frame_ms']:.2f} | "
            f"{row['field_ms']:.2f} | {row['peak_mib']:.1f} | {row['queries']} | {row['bitwise_checks_passed']} |"
        )
    report += [
        "", "逐位一致检查涵盖默认筛选、关闭占据筛选和直接使用监督占据三种路径，同时比较输出与代理点状态。",
        "",
        "## 剪枝后蒸馏", "",
        "使用 bridge、pantheon 作教师分数训练，neuschwanstein、eiffel 作留出验证。",
        "",
        "| 剪枝目标 | 剩余首层通道 | 留出视点 | 蒸馏前后阈值翻转率 | 蒸馏前后占据集合 IoU |",
        "| ---: | ---: | --- | ---: | ---: |",
    ]
    if quality.is_file():
        for group in json.loads(quality.read_text()):
            for before, after in zip(group["before"], group["after"]):
                report.append(
                    f"| {group['ratio']:.0%} | {group['head_width']} | {after['capture']} | "
                    f"{before['threshold_flip_fraction']:.2%} → {after['threshold_flip_fraction']:.2%} | "
                    f"{before['occupied_set_iou']:.4f} → {after['occupied_set_iou']:.4f} |"
                )
    report += ["", "剪枝质量指标以原模型为参照。运行失败和超时见 status.jsonl。"]
    (queue.directory / "report.md").write_text("\n".join(report) + "\n")


def main(args):
    queue = Queue(args.directory.resolve(), time.monotonic() + args.hours * 3600)
    source = args.source.resolve()
    target = queue.directory / "distillation"
    quality = target / "quality.json"
    train = [source / view / "queries.pt" for view in ("bridge-1", "pantheon-0")]
    evaluation = [source / view / "queries.pt" for view in ("neuschwanstein-0", "eiffel-1")]
    queue.run("distill-head", "distill_head.py", [
        "--train", *train, "--eval", *evaluation, "--output", target,
    ], target / "complete", timeout=1200)
    rows = run_fields(queue)
    write_report(queue, rows, quality)
    print(f"Continuation produced {len(rows)} field measurements; distillation present: {quality.is_file()}")
    if not rows or not quality.is_file():
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--hours", type=float, default=2)
    main(parser.parse_args())
