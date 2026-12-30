"""Measure disjoint GPU stages without relying on CUPTI tracing."""
import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from preflight import load_occupancy_model
from replay import configure, occ


def benchmark(cases, model, dtype, repeats):
    events = {}

    def instrument(fn, name):
        def wrapped(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            output = fn(*args, **kwargs)
            stop.record()
            events.setdefault(name, []).append((start, stop))
            return output
        return wrapped

    modules = {
        "global": [model.global_transformer],
        "local": list(model.local_transformers),
        "query_embedding": [model.x_embedding],
        "linear_head": [model.linear1, model.linear2, model.linear3],
    }
    per_repeat = []
    with ExitStack() as stack:
        stack.enter_context(patch.object(occ, "get_knn_points", instrument(occ.get_knn_points, "knn")))
        for label, group in modules.items():
            for module in group:
                stack.enter_context(patch.object(module, "forward", instrument(module.forward, label)))
        device = next(model.parameters()).device
        for iteration in range(repeats + 1):
            totals = {}
            for case in cases:
                inputs = [tensor.to(device) for tensor in case]
                torch.manual_seed(9)
                events.clear()
                with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                    instrument(model, "total")(*inputs)
                torch.cuda.synchronize()
                for name, pairs in events.items():
                    totals[name] = totals.get(name, 0.0) + sum(a.elapsed_time(b) for a, b in pairs)
            totals["other"] = totals["total"] - sum(v for k, v in totals.items() if k != "total")
            if iteration:
                per_repeat.append(totals)
    return {stage + "_ms": median(row[stage] for row in per_repeat) for stage in per_repeat[0]}


def main(args):
    device = torch.device("cuda:0")
    model = load_occupancy_model(device)
    torch.set_float32_matmul_precision("highest")
    dtype = configure(model, args.mode, args.output)
    records = []
    for path in args.queries:
        samples = torch.load(path, weights_only=True, map_location="cpu")
        row = {"view": path.parent.name, "mode": args.mode, "batches": len(samples),
               "queries": sum(case[1].shape[1] for case in samples)}
        row.update(benchmark(samples, model, dtype, repeats=args.repeats))
        records.append(row)
        print(row, flush=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, nargs="+", required=True)
    parser.add_argument("--mode", choices=("fp32", "sdpa"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    with torch.inference_mode():
        main(parser.parse_args())
