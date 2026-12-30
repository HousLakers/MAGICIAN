"""Refine the SDPA neighborhood-size and global-sample comparison."""
import argparse
import json
import statistics
import time
from pathlib import Path

from continue_run import ENTRY
from overnight import Queue


MODES = ("sdpa", "sdpa-k14", "sdpa-k12", "sdpa-k8", "sdpa-seq1024")


def main(args):
    queue = Queue(args.directory.resolve(), time.monotonic() + 3600)
    source = args.source.resolve()
    rows = []
    for _, scene, view in ENTRY:
        queries = source / f"{scene}-{view}" / "queries.pt"
        for mode in MODES:
            path = queue.directory / f"{scene}-{view}-{mode}.json"
            if queue.run(f"{scene}-{view}-{mode}", "replay.py", [
                "--queries", queries, "--output", path, "--mode", mode,
            ], path, timeout=300):
                rows.append(json.loads(path.read_text()))
    baseline = {row["capture"]: row["mean_view_network_ms"] for row in rows if row["mode"] == "sdpa"}
    ranked = []
    for mode in MODES:
        measured = [row for row in rows if row["mode"] == mode and row["capture"] in baseline]
        if not measured:
            continue
        ranked.append({
            "mode": mode, "views": len(measured),
            "speedup_vs_sdpa": statistics.median(
                baseline[row["capture"]] / row["mean_view_network_ms"] for row in measured),
            "max_threshold_flip_fraction_vs_fp32": max(row["threshold_flip_fraction"] for row in measured),
            "min_occupied_set_iou_vs_fp32": min(row["occupied_set_iou"] for row in measured),
        })
    (queue.directory / "ranking.json").write_text(json.dumps(ranked, indent=2) + "\n")
    eligible = [row for row in ranked if row["views"] == len(ENTRY) and row["speedup_vs_sdpa"] > 1.03
                and row["max_threshold_flip_fraction_vs_fp32"] <= 0.01]
    if eligible:
        best = max(eligible, key=lambda row: row["speedup_vs_sdpa"])["mode"]
        for dataset, scene, view in ENTRY:
            output = queue.directory / f"{scene}-{view}-field-{best}"
            queue.run(f"{scene}-{view}-field-{best}", "capture.py", [
                "--dataset", dataset, "--scene", scene, "--view", view, "--mode", best,
                "--output", output, "--skip-record", "--repeats", 12,
            ], output / "frame_baseline.json", timeout=600)
    print(json.dumps(ranked, indent=2))
    if not ranked:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    main(parser.parse_args())
