"""Run checkpoint-controlled GPU occupancy ablations on captured real grids."""
import argparse
import importlib
import json
import math
import statistics
from pathlib import Path

import torch
from pytorch3d.ops import knn_points
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from preflight import load_occupancy_model

attention = importlib.import_module("macarons.networks.Attention")
occ = importlib.import_module("macarons.networks.SconeOcc")


def efficient_attention(q, k, v, mask=None, dropout=None):
    if mask is not None or (dropout is not None and dropout.training):
        raise ValueError("This replay uses unmasked evaluation attention")
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        return F.scaled_dot_product_attention(q, k, v)


def pytorch3d_knn(x, pc, k):
    out = knn_points(x.float(), pc.float(), K=k, return_nn=True)
    return out.knn, out.dists.sqrt(), out.idx


def tiled_knn(x, pc, k):
    distances = []
    indices = []
    for queries in x.split(512, dim=1):
        dists = torch.cdist(queries.float(), pc.float())
        dists, neighbors = dists.topk(k, dim=-1, largest=False)
        distances.append(dists)
        indices.append(neighbors)
    indices = torch.cat(indices, dim=1)
    return occ.knn_gather(pc, indices), torch.cat(distances, dim=1), indices


def profile_case(model, batch, output):
    from contextlib import ExitStack
    from unittest.mock import patch

    from torch.profiler import ProfilerActivity, profile, record_function

    def instrument(fn, label):
        def wrapped(*args, **kwargs):
            with record_function(label):
                return fn(*args, **kwargs)
        return wrapped

    with ExitStack() as stack:
        stack.enter_context(patch.object(occ, "get_knn_points", instrument(occ.get_knn_points, "occ.knn")))
        modules = {
            "occ.global_encoder": model.global_transformer,
            "occ.query_embedding": model.x_embedding,
            "occ.prediction_linear1": model.linear1,
            "occ.prediction_linear2": model.linear2,
            "occ.prediction_linear3": model.linear3,
        }
        modules.update({f"occ.local_encoder.{i}": item for i, item in enumerate(model.local_transformers)})
        for label, module in modules.items():
            stack.enter_context(patch.object(module, "forward", instrument(module.forward, label)))
        torch.manual_seed(9)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as trace:
            model(*batch)
            torch.cuda.synchronize()
        trace.export_chrome_trace(str(output.with_suffix(".trace.json")))
        output.with_suffix(".profile.txt").write_text(
            trace.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
            + "\n\n"
            + trace.key_averages().table(sort_by="cuda_time_total", row_limit=40)
        )


def pruned_pair(first, second, ratio, masked, scores=None):
    if scores is None:
        scores = first.weight.norm(dim=1) * second.weight.norm(dim=0)
    count = round(first.out_features * (1 - ratio))
    keep = scores.topk(count).indices.sort().values
    if masked:
        removed = torch.ones(first.out_features, dtype=torch.bool, device=keep.device)
        removed[keep] = False
        second.weight[:, removed] = 0
        return first, second
    device = first.weight.device
    reduced_first = nn.Linear(first.in_features, count, device=device)
    reduced_second = nn.Linear(count, second.out_features, device=device)
    reduced_first.weight.copy_(first.weight[keep])
    reduced_first.bias.copy_(first.bias[keep])
    reduced_second.weight.copy_(second.weight[:, keep])
    reduced_second.bias.copy_(second.bias)
    return reduced_first, reduced_second


def prune_local_ffn(model, ratio):
    for transformer in model.local_transformers:
        for encoder in transformer.encoders:
            ff = encoder.ff
            ff.linear1, ff.linear2 = pruned_pair(ff.linear1, ff.linear2, ratio, masked=False)


def configure(model, mode, output):
    dtype = None
    sdpa_modes = ("sdpa", "sdpa-k8", "sdpa-k12", "sdpa-k14", "sdpa-k15", "sdpa-seq1024")
    if mode == "tf32":
        torch.set_float32_matmul_precision("high")
    elif mode in sdpa_modes or mode in ("fp16", "fp16-k8"):
        dtype = torch.float16
    elif mode == "bf16":
        dtype = torch.bfloat16
    if mode in sdpa_modes:
        attention.attention = efficient_attention
    if mode == "pytorch3d-knn":
        occ.get_knn_points = pytorch3d_knn
    elif mode == "tiled-knn":
        occ.get_knn_points = tiled_knn
    elif mode == "depth1":
        for transformer in [model.global_transformer, *model.local_transformers]:
            transformer.encoders = transformer.encoders[:1]
    elif mode == "scale2":
        model.n_scale = 2
        model.local_transformers = model.local_transformers[:2]
        dropped_start = model.global_feature_dim + 2 * model.local_feature_dim
        dropped_end = dropped_start + model.local_feature_dim
        first = model.linear1
        model.linear1 = nn.Linear(first.in_features - model.local_feature_dim, first.out_features,
                                  device=first.weight.device)
        model.linear1.weight.copy_(torch.cat((first.weight[:, :dropped_start], first.weight[:, dropped_end:]), dim=1))
        model.linear1.bias.copy_(first.bias)
    elif mode in ("seq1024", "sdpa-seq1024"):
        model.seq_len = 1024
    elif mode == "seq512":
        model.seq_len = 512
    elif mode in ("k8", "fp16-k8", "sdpa-k8"):
        model.k_for_knn = 8
    elif mode in ("sdpa-k12", "sdpa-k14", "sdpa-k15"):
        model.k_for_knn = int(mode.removeprefix("sdpa-k"))
    elif mode in ("prune25", "prune50", "mask25", "prune25-fp16"):
        ratio = 0.5 if mode == "prune50" else 0.25
        masked = mode == "mask25"
        model.linear1, model.linear2 = pruned_pair(model.linear1, model.linear2, ratio, masked)
        if mode == "prune25-fp16":
            dtype = torch.float16
        torch.save({
            "mode": mode,
            "head_width": model.linear1.out_features,
            "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
        }, output.with_suffix(".pth"))
    elif mode == "compile-head":
        model.linear1 = torch.compile(model.linear1, dynamic=True)
    return dtype


def percentile(values, quantile):
    return sorted(values)[max(0, math.ceil(quantile * len(values)) - 1)]


def run(args):
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    model = load_occupancy_model(device)
    captures = torch.load(args.queries, map_location="cpu", weights_only=True)
    if not captures:
        raise RuntimeError("No queries to replay")
    references = []
    for case in captures:
        batch = tuple(t.to(device) for t in case)
        torch.manual_seed(9)
        references.append(model(*batch).float().cpu())
    if args.profile:
        largest = max(captures, key=lambda case: case[1].shape[1])
        profile_case(model, tuple(t.to(device) for t in largest), args.output)
    dtype = configure(model, args.mode, args.output)
    ratio = args.local_ffn_prune
    if args.local_ffn_checkpoint is not None:
        checkpoint = torch.load(args.local_ffn_checkpoint, map_location="cpu", weights_only=True)
        ratio = checkpoint["ratio"]
        prune_local_ffn(model, ratio)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    elif ratio:
        prune_local_ffn(model, ratio)
    timings = []
    expected_count = 0
    intersection = union = flips = total = near_total = near_flips = 0
    abs_error = 0.0
    max_error = 0.0
    torch.cuda.reset_peak_memory_stats()
    for case, reference in zip(captures, references):
        batch = tuple(t.to(device) for t in case)
        expected_count += batch[1].shape[1]
        for iteration in range(args.repeats + 1):
            torch.manual_seed(9)
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                prediction = model(*batch)
            stop.record()
            stop.synchronize()
            if iteration:
                timings.append(start.elapsed_time(stop))
        actual = prediction.float().cpu()
        if not torch.isfinite(actual).all():
            raise RuntimeError(f"{args.mode} produced a nonfinite occupancy score")
        errors = (reference - actual).abs()
        ref_occ, pred_occ = reference > 0.5, actual > 0.5
        changed = pred_occ != ref_occ
        abs_error += errors.sum().item()
        max_error = max(max_error, errors.max().item())
        flips += changed.sum().item()
        if args.threshold_band is not None:
            near = (reference - 0.5).abs() <= args.threshold_band
            near_total += near.sum().item()
            near_flips += (changed & near).sum().item()
        intersection += (pred_occ & ref_occ).sum().item()
        union += (pred_occ | ref_occ).sum().item()
        total += actual.numel()
    row = {
        "mode": args.mode,
        "capture": args.queries.parent.name,
        "queries": expected_count,
        "cases": len(captures),
        "p50_batch_ms": statistics.median(timings),
        "p95_batch_ms": percentile(timings, 0.95),
        "mean_view_network_ms": sum(timings) / args.repeats,
        "queries_per_second": expected_count * args.repeats * 1000 / sum(timings),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "parameters": sum(t.numel() for t in model.parameters()),
        "score_mae": abs_error / total,
        "score_max_error": max_error,
        "threshold_flip_fraction": flips / total,
        "occupied_set_iou": intersection / union if union else 1.0,
    }
    if ratio:
        row["local_ffn_prune"] = ratio
        row["distilled"] = args.local_ffn_checkpoint is not None and checkpoint.get("distilled", True)
    if args.threshold_band is not None:
        row["near_threshold_queries"] = near_total
        row["near_threshold_flip_fraction"] = near_flips / near_total if near_total else None
    args.output.write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", required=True, choices=(
        "fp32", "tf32", "fp16", "bf16", "sdpa", "pytorch3d-knn", "seq1024", "seq512",
        "sdpa-k8", "sdpa-k12", "sdpa-k14", "sdpa-k15", "sdpa-seq1024",
        "k8", "fp16-k8", "tiled-knn", "scale2", "depth1", "prune25", "prune50", "mask25", "prune25-fp16", "compile-head",
    ))
    local = parser.add_mutually_exclusive_group()
    local.add_argument("--local-ffn-prune", type=float, choices=(0.125, 0.25), default=0)
    local.add_argument("--local-ffn-checkpoint", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--threshold-band", type=float,
                        help="also report threshold flips within this distance from 0.5")
    parser.add_argument("--repeats", type=int, default=5)
    with torch.inference_mode():
        run(parser.parse_args())
