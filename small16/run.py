"""Train both 16D students and export held-out metrics and interactive samples."""
import argparse
import copy
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from data import ROOT, analytic_shapes, load_occupancy_model, prepare_view
from model import CONCEPTS, SmallOccupation, geometry

TRAIN = ("bridge-1", "pantheon-0")
TEST = ("neuschwanstein-0", "neuschwanstein-1", "eiffel-1")


def save_json(path, content):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(content, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def to_device(data, device):
    return {key: value.to(device) for key, value in data.items()}


def fit(model, train, epochs, device):
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    generator = torch.Generator(device=device).manual_seed(121)
    model.train()
    for epoch in range(epochs):
        for idx in torch.randperm(len(train["target"]), device=device, generator=generator).split(512):
            optimizer.zero_grad(set_to_none=True)
            prediction, _ = model(train["offsets"][idx], train["fixed"][idx], train["geometry"][idx])
            loss = F.mse_loss(prediction, train["target"][idx])
            loss.backward()
            optimizer.step()
        scheduler.step()
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, last minibatch MSE {loss.item():.6g}", flush=True)
    model.eval()


@torch.inference_mode()
def score(model, data, include_geometry=True):
    pieces = []
    for start in range(0, len(data["target"]), 1024):
        span = slice(start, start + 1024)
        descriptors = data["geometry"][span] if include_geometry else None
        scores, _ = model(data["offsets"][span], data["fixed"][span], descriptors)
        pieces.append(scores)
    return torch.cat(pieces)


def metrics(prediction, target):
    mask = target > 0.5
    predicted = prediction > 0.5
    near = (target - 0.5).abs() <= 0.05
    changed = predicted != mask
    union = (predicted | mask).sum().item()
    return {
        "queries": target.numel(), "mae": (prediction - target).abs().mean().item(),
        "flip": changed.float().mean().item(),
        "near_queries": near.sum().item(), "near_flip": changed[near].float().mean().item() if near.any() else None,
        "iou": (predicted & mask).sum().item() / union if union else 1.0,
    }


@torch.inference_mode()
def timing(model, view):
    for _ in range(2):
        score(model, view, include_geometry=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_alloc = torch.cuda.memory_allocated()
    times = []
    for _ in range(5):
        start = time.perf_counter()
        score(model, view, include_geometry=False)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return {"p50_ms": sorted(times)[2], "p95_ms": max(times),
            "peak_extra_mib": (torch.cuda.max_memory_allocated() - start_alloc) / 2**20}


@torch.inference_mode()
def representations(model, data, limit=4096):
    inputs = []
    encoded = []
    selected = torch.randperm(len(data["target"]), generator=torch.Generator().manual_seed(38))[:limit]
    selected = selected.to(data["target"].device)
    for batch in selected.split(512):
        _, traces = model(data["offsets"][batch], data["fixed"][batch], data["geometry"][batch], inspect=True)
        before, after, _ = traces[0]
        inputs.append(before.flatten(0, 1))
        encoded.append(after.flatten(0, 1))
    return [torch.cat(inputs), torch.cat(encoded)], data["geometry"][selected, 0].flatten(0, 1)


def probe(train_features, target, test_features, truth):
    mean = train_features.mean(0)
    std = train_features.std(0, unbiased=False).clamp_min(1e-6)
    target_mean = target.mean(0)
    a = (train_features - mean) / std
    b = (test_features - mean) / std
    weights = torch.linalg.solve(a.T @ a + 0.01 * torch.eye(a.shape[1], device=a.device),
                                 a.T @ (target - target_mean))
    predicted = b @ weights + target_mean
    variance = (truth - truth.mean(0)).square().sum(0).clamp_min(1e-9)
    r2 = 1 - (predicted - truth).square().sum(0) / variance
    target_std = target.std(0, unbiased=False).clamp_min(1e-6)
    correlations = a.T @ ((target - target_mean) / target_std) / len(a)
    test_truth = (truth - truth.mean(0)) / truth.std(0, unbiased=False).clamp_min(1e-6)
    test_standardized = (b - b.mean(0)) / b.std(0, unbiased=False).clamp_min(1e-6)
    test_corr = test_standardized.T @ test_truth / len(b)
    winner = correlations.abs().argmax(-1)
    rows = torch.arange(len(winner), device=a.device)
    return {"r2": r2.cpu().tolist(),
            "channels": [
                {"concept": CONCEPTS[int(k)], "train_r": float(m), "test_r": float(n)}
                for k, m, n in zip(winner, correlations[rows, winner], test_corr[rows, winner])
            ]}


@torch.inference_mode()
def samples(model, views, probes):
    result = {}
    layer = model.scales[0].blocks[0]
    q, k, v = layer.attention.in_proj_weight.chunk(3)
    matrices = {"Q": q, "K": k, "V": v, "out": layer.attention.out_proj.weight,
                "ffn1": layer.ffn[0].weight, "ffn2": layer.ffn[2].weight}
    if model.scales[0].embedding is not None:
        matrices["embedding1"] = model.scales[0].embedding[0].weight
        matrices["embedding2"] = model.scales[0].embedding[2].weight
    for view, data in views.items():
        selected = (data["target"].flatten() - 0.5).abs().argsort()[:5].tolist()
        entries = []
        for index in selected:
            items = [data[key][index:index + 1] for key in ("offsets", "fixed", "geometry")]
            prediction, traces = model(*items, inspect=True)
            before, after, heads = traces[0]
            effects = {}
            for stage in ("input", "encoded"):
                effects[stage] = [float(model(*items, mask=(0, stage, channel))[0] - prediction)
                                  for channel in range(16)]
            entries.append({
                "index": index, "query": data["query"][index].cpu().tolist(),
                "offsets": items[0][0, 0].cpu().tolist(),
                "teacher": float(data["target"][index]), "score": float(prediction),
                "input": before[0].cpu().tolist(), "encoded": after[0].cpu().tolist(),
                "attention": [value[0].cpu().tolist() for value in heads], "effects": effects,
            })
        result[view] = entries
    label = lambda stage: {view: item[stage]["channels"] for view, item in probes.items()}
    return {"views": result, "connections": {key: val.cpu().tolist() for key, val in matrices.items()},
            "labels": {stage: label(stage) for stage in ("input", "encoded")}}


def combine(views):
    return {key: torch.cat([view[key] for view in views]) for key in views[0]}


def make_model(teacher, predefined, data, device):
    dims = (0, 1, 2)
    return SmallOccupation(copy.deepcopy(teacher), predefined, data.mean(dims),
                           data.std(dims, unbiased=False).clamp_min(1e-5)).to(device)


def synthetic_data(seed, count, device):
    offsets, labels = analytic_shapes(seed, count, device)
    return {"offsets": offsets, "geometry": geometry(offsets), "target": labels,
            "fixed": torch.zeros(count, 512, device=device)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "runs/small16")
    parser.add_argument("--train-queries", type=int, default=12000)
    parser.add_argument("--test-queries", type=int, default=16000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--reuse-trained", action="store_true", help="regenerate probes and visualizations")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    teacher = load_occupancy_model(device)
    views = {}
    for view in (*TRAIN, *TEST):
        limit = args.train_queries if view in TRAIN else args.test_queries
        cache = args.output / f"cache-{view}-{limit}.pt"
        if not cache.exists():
            prepared = prepare_view(teacher, ROOT / "data/small16-replay" / view / "queries.pt", limit, device)
            temp = cache.with_suffix(".tmp")
            torch.save(prepared, temp)
            temp.replace(cache)
        views[view] = to_device(torch.load(cache, map_location="cpu", weights_only=True), device)
        print(f"Prepared {view}: {len(views[view]['target'])} matched queries", flush=True)
    train = combine([views[v] for v in TRAIN])
    test = {v: views[v] for v in TEST}
    synthetic_train = synthetic_data(41, 8192, device)
    synthetic_test = synthetic_data(42, 4096, device)
    previous = json.loads((args.output / "metrics.json").read_text()) if args.reuse_trained else {}
    reports, visualization = {}, {"concepts": CONCEPTS, "models": {}}
    for name, predefined in (("learned", False), ("geometry", True)):
        torch.manual_seed(23)
        student = make_model(teacher, predefined, train["geometry"], device)
        checkpoint = args.output / f"{name}.pth"
        if args.reuse_trained:
            state = torch.load(checkpoint, map_location=device, weights_only=True)
            student.load_state_dict(state["model"], strict=True)
            student.eval()
            synthetic = previous[name]["synthetic_truth"]
        else:
            torch.manual_seed(23)
            synthetic_model = make_model(teacher, predefined, synthetic_train["geometry"], device)
            synthetic_model.local_weights = torch.nn.Parameter(
                torch.randn_like(synthetic_model.local_weights) * 0.02
            )
            synthetic_model.tail = torch.nn.Sequential(torch.nn.Linear(512, 1), torch.nn.Sigmoid()).to(device)
            print(f"Synthetic calibration: {name}", flush=True)
            fit(synthetic_model, synthetic_train, 30, device)
            synthetic = metrics(score(synthetic_model, synthetic_test), synthetic_test["target"])
            del synthetic_model
            print(f"Real data: {name}", flush=True)
            fit(student, train, args.epochs, device)
            torch.save({"model": student.state_dict(), "predefined": predefined}, checkpoint)
        train_features, target = representations(student, train)
        comparison = {}
        probes = {}
        for view, data in test.items():
            comparison[view] = metrics(score(student, data), data["target"]) | timing(student, data)
            features, truth = representations(student, data)
            probes[view] = {
                stage: probe(train_features[i], target, features[i], truth)
                for i, stage in enumerate(("input", "encoded"))
            }
        reports[name] = {"synthetic_truth": synthetic, "real_teacher": comparison, "geometry_probes": probes,
                         "trainable_parameters": sum(p.numel() for p in student.parameters() if p.requires_grad)}
        visualization["models"][name] = samples(student, test, probes)
        save_json(args.output / "metrics.json", reports)
        save_json(args.output / "visuals.json", visualization)
    print(json.dumps({key: value["real_teacher"] for key, value in reports.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
