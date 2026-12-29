"""Resume or run the bounded single-view occupancy experiment queue."""
import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
MODES = (
    "fp32", "tf32", "fp16", "bf16", "sdpa", "pytorch3d-knn", "tiled-knn", "seq1024",
    "seq512", "k8", "scale2", "depth1", "mask25", "prune25", "prune50",
    "fp16-k8", "prune25-fp16", "compile-head",
)
SCENES = (
    ("data/step4_e02_capture", "neuschwanstein", 0),
    ("data/Macarons++", "neuschwanstein", 1),
    ("data/Macarons++", "bridge", 0),
    ("data/Macarons++", "pantheon", 0),
    ("data/Macarons++", "eiffel", 0),
)


class Queue:
    def __init__(self, directory, deadline):
        self.directory = directory
        self.deadline = deadline
        directory.mkdir(parents=True, exist_ok=True)
        self.logs = directory / "logs"
        self.logs.mkdir(exist_ok=True)
        self.status = directory / "status.jsonl"
        self.last_exit = None

    def run(self, name, script, args, result, timeout):
        self.last_exit = None
        if result.is_file():
            return True
        left = int(self.deadline - time.monotonic())
        if left <= 30:
            return False
        print(f"Starting {name}", flush=True)
        log = self.logs / f"{name}.log"
        begin = time.monotonic()
        with log.open("a") as stream:
            try:
                process = subprocess.run(
                    [sys.executable, "-u", str(HERE / script), *map(str, args)],
                    cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=min(timeout, left - 20),
                    check=False,
                )
                self.last_exit = process.returncode
                status = "ok" if process.returncode == 0 and result.is_file() else f"exit {process.returncode}"
            except subprocess.TimeoutExpired:
                status = "timeout"
        with self.status.open("a") as stream:
            stream.write(json.dumps({"name": name, "status": status,
                                     "seconds": round(time.monotonic() - begin, 2), "log": str(log)}) + "\n")
        print(f"{name}: {status}", flush=True)
        return status == "ok"


def load_rows(paths):
    return [json.loads(path.read_text()) for path in paths]


def summarize(directory):
    rows = load_rows(sorted(path for path in (directory / "replay").glob("*.json")
                            if not path.name.endswith(".trace.json")))
    rows = [row for row in rows if "mode" in row]
    if rows:
        with (directory / "replay.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    frames = []
    for path in sorted(directory.glob("*/frame_baseline.json")):
        row = json.loads(path.read_text())
        timings = row["timed_repeats"]
        frames.append({
            "scene": row["scene"], "view": row["view"], "mode": row.get("mode", "fp32"),
            "chunk_size": row["chunk_size"],
            "frame_p50_ms": statistics.median(x["frame_ms"] for x in timings),
            "frame_p95_ms": sorted(x["frame_ms"] for x in timings)[math.ceil(0.95 * len(timings)) - 1],
            "network_p50_ms": statistics.median(x["network_ms"] for x in timings),
            "network_queries": timings[0]["network_queries"],
            "occupied_points": timings[0]["occupied_points"],
            "peak_allocated_bytes": max(x["peak_allocated_bytes"] for x in timings),
        })
    if frames:
        with (directory / "frames.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(frames[0]))
            writer.writeheader()
            writer.writerows(frames)
    return rows


def rank(rows):
    baseline = {row["capture"]: row["mean_view_network_ms"] for row in rows if row["mode"] == "fp32"}
    candidates = {}
    for row in rows:
        if row["mode"] == "fp32" or row["capture"] not in baseline:
            continue
        candidates.setdefault(row["mode"], []).append(row)
    ranked = []
    for mode, measurements in candidates.items():
        ratios = [baseline[row["capture"]] / row["mean_view_network_ms"] for row in measurements]
        worst_flip = max(row["threshold_flip_fraction"] for row in measurements)
        ranked.append({
            "mode": mode, "views": len(measurements), "median_speedup": statistics.median(ratios),
            "max_threshold_flip_fraction": worst_flip,
            "min_occupied_set_iou": min(row["occupied_set_iou"] for row in measurements),
        })
    return sorted(ranked, key=lambda item: (-item["views"], -item["median_speedup"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--hours", type=float, default=7)
    args = parser.parse_args()
    directory = args.directory.resolve()
    queue = Queue(directory, time.monotonic() + args.hours * 3600)
    (directory / "replay").mkdir(exist_ok=True)
    with (directory / "run_metadata.txt").open("a") as stream:
        print(time.strftime("%Y-%m-%d %H:%M:%S %z"), file=stream, flush=True)
        subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, stdout=stream, check=True)
    captures = []
    for dataset, scene, view in SCENES:
        scene_path = ROOT / dataset / scene / "settings.json"
        view_count = len(json.loads(scene_path.read_text())["camera"]["start_positions"])
        for candidate in range(view, min(view + 3, view_count)):
            folder = directory / f"{scene}-{candidate}"
            base = ["--dataset", dataset, "--scene", scene, "--view", candidate, "--output", folder]
            for chunk in (20000, 4096, 1024):
                ready = queue.run(f"capture-{scene}-{candidate}-{chunk}", "capture.py",
                                  [*base, "--chunk", chunk], folder / "frame_baseline.json", timeout=1200)
                if ready and (folder / "queries.pt").is_file():
                    captures.append((dataset, scene, candidate, folder, chunk))
                    break
                if queue.last_exit == 3:
                    break
            if ready and (folder / "queries.pt").is_file():
                break
        summarize(directory)
    for _, scene, view, folder, _ in captures:
        for mode in MODES:
            output = directory / "replay" / f"{scene}-{view}-{mode}.json"
            base = ["--queries", folder / "queries.pt", "--output", output, "--mode", mode]
            profile_args = ["--profile"] if mode == "fp32" and folder == captures[0][3] else []
            ready = queue.run(f"replay-{scene}-{view}-{mode}", "replay.py", [*base, *profile_args],
                              output, timeout=360 if mode == "compile-head" else 180)
            if not ready and profile_args:
                queue.run(f"replay-{scene}-{view}-{mode}-without-profiler", "replay.py", base, output, timeout=180)
            summarize(directory)
    ranking = rank(summarize(directory))
    (directory / "ranking.json").write_text(json.dumps(ranking, indent=2) + "\n")
    winners = [row["mode"] for row in ranking if row["median_speedup"] > 1
               and row["max_threshold_flip_fraction"] <= 0.01][:3]
    for dataset, scene, view, folder, _ in captures:
        baseline = json.loads((folder / "frame_baseline.json").read_text())
        for mode in winners:
            if mode == "compile-head":
                continue
            output = directory / f"{scene}-{view}-field-{mode}"
            queue.run(f"field-{scene}-{view}-{mode}", "capture.py", [
                "--dataset", dataset, "--scene", scene, "--view", view, "--mode", mode,
                "--chunk", baseline["chunk_size"], "--repeats", 10, "--output", output, "--skip-record",
            ], output / "frame_baseline.json", timeout=1200)
            summarize(directory)
    state = "complete" if time.monotonic() < queue.deadline - 30 else "budget reached"
    (directory / "finished.json").write_text(json.dumps({
        "state": state, "usable_views": len(captures), "retested_modes": winners,
        "labeled_quality": "not evaluated; ground-truth label corpus not configured",
    }, indent=2) + "\n")
    print(f"Experiment queue {state}; usable views: {len(captures)}", flush=True)
    if not captures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
