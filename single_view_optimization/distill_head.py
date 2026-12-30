"""Refit structurally pruned heads using teacher scores from separate scenes."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from preflight import load_occupancy_model
from replay import pruned_pair


def collect(model, paths, device, max_queries):
    cases = []
    for path in paths:
        data = torch.load(path, map_location="cpu", weights_only=True)
        total_queries = sum(case[1].shape[1] for case in data)
        generator = torch.Generator().manual_seed(29)
        selected = torch.randperm(total_queries, generator=generator)[:max_queries].sort().values
        features, labels = [], []
        first_query = 0
        for case in data:
            count = case[1].shape[1]
            indices = selected[(selected >= first_query) & (selected < first_query + count)] - first_query
            first_query += count
            if not indices.numel():
                continue

            def take(module, tensors):
                features.append(tensors[0][0, indices.to(device)].cpu())

            handle = model.linear1.register_forward_pre_hook(take)
            try:
                with torch.no_grad():
                    torch.manual_seed(9)
                    prediction = model(*(tensor.to(device) for tensor in case))
                    labels.append(prediction[0, indices.to(device)].cpu())
            finally:
                handle.remove()
        cases.append((path.parent.name, torch.cat(features), torch.cat(labels)))
    return cases


def make_head(model):
    return nn.Sequential(*(copy.deepcopy(layer) for layer in (
        model.linear1, model.non_linear1, model.linear2, model.non_linear2,
        model.linear3, model.non_linear3,
    )))


def evaluate(head, sources, device):
    results = []
    with torch.no_grad():
        for view, features, labels in sources:
            prediction = torch.cat([head(chunk.to(device)).cpu() for chunk in features.split(2048)])
            occupied = prediction > 0.5
            target = labels > 0.5
            intersection = (occupied & target).sum().item()
            union = (occupied | target).sum().item()
            results.append({
                "capture": view,
                "queries": labels.numel(),
                "mae": (prediction - labels).abs().mean().item(),
                "threshold_flip_fraction": (occupied != target).float().mean().item(),
                "occupied_set_iou": intersection / union if union else 1.0,
            })
    return results


def train(head, training, epochs, device):
    features = torch.cat([part for _, part, _ in training])
    labels = torch.cat([part for _, _, part in training])
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    generator = torch.Generator().manual_seed(31)
    head.train()
    for epoch in range(epochs):
        for indices in torch.randperm(len(labels), generator=generator).split(512):
            observed = features[indices].to(device)
            expected = labels[indices].to(device)
            predicted = head(observed)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(predicted, expected)
            loss.backward()
            optimizer.step()
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, last-batch MSE {loss.item():.6g}", flush=True)
    return head.eval()


def main(args):
    torch.manual_seed(31)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    model = load_occupancy_model(device)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    quality = output / "quality.json"
    rows = json.loads(quality.read_text()) if quality.is_file() else []
    finished = {row["ratio"] for row in rows}
    pending = sorted({0.10, 0.25, 0.50} - finished)
    if pending:
        training = collect(model, args.train, device, args.queries)
        evaluation = collect(model, args.eval, device, args.queries)
    for ratio in pending:
        print(f"Pruning {ratio:.0%} of first hidden layer", flush=True)
        head = make_head(model)
        with torch.no_grad():
            head[0], head[2] = pruned_pair(head[0], head[2], ratio, masked=False)
        before = evaluate(head, evaluation, device)
        train(head, training, args.epochs, device)
        after = evaluate(head, evaluation, device)
        path = output / f"head-{round(100 * ratio)}.pth"
        torch.save({"head_width": head[0].out_features, "head": head.state_dict()}, path)
        rows.append({
            "ratio": ratio, "head_width": head[0].out_features,
            "head_parameters": sum(weight.numel() for weight in head.parameters()),
            "before": before, "after": after,
        })
        draft = quality.with_suffix(".tmp")
        draft.write_text(json.dumps(rows, indent=2) + "\n")
        draft.replace(quality)
        print(json.dumps(rows[-1]), flush=True)
    (output / "complete").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--eval", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--queries", type=int, default=20000)
    main(parser.parse_args())
