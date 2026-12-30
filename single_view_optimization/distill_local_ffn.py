"""Regress pruned local FFN outputs to the original FFNs on captured views."""
import argparse
import copy
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

from preflight import load_occupancy_model
from replay import prune_local_ffn


def local_ffns(model):
    return [encoder.ff for transformer in model.local_transformers for encoder in transformer.encoders]


@torch.no_grad()
def collect(model, paths, tokens_per_case, device):
    layers = local_ffns(model)
    features = [[] for _ in layers]
    targets = [[] for _ in layers]
    generator = torch.Generator(device=device).manual_seed(61)

    def collect_layer(i):
        def save(module, inputs, output):
            source = inputs[0].flatten(0, -2)
            result = output.flatten(0, -2)
            indices = torch.randperm(len(source), device=device, generator=generator)[:tokens_per_case]
            features[i].append(source.index_select(0, indices).cpu())
            targets[i].append(result.index_select(0, indices).cpu())
        return save

    with ExitStack() as stack:
        for i, layer in enumerate(layers):
            handle = layer.register_forward_hook(collect_layer(i))
            stack.callback(handle.remove)
        for path in paths:
            for case in torch.load(path, map_location="cpu", weights_only=True):
                torch.manual_seed(9)
                model(*(tensor.to(device) for tensor in case))
    return [(torch.cat(x).to(device), torch.cat(y).to(device)) for x, y in zip(features, targets)]


def train_layer(layer, dataset, epochs, device):
    features, target = dataset
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    generator = torch.Generator(device=device).manual_seed(62)
    with torch.no_grad():
        before = F.mse_loss(layer(features), target).item()
    for _ in range(epochs):
        for indices in torch.randperm(len(target), device=device, generator=generator).split(512):
            optimizer.zero_grad(set_to_none=True)
            prediction = layer(features[indices])
            F.mse_loss(prediction, target[indices]).backward()
            optimizer.step()
        scheduler.step()
    with torch.no_grad():
        after = F.mse_loss(layer(features), target).item()
    return before, after


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--tokens-per-case", type=int, default=512)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    teacher = load_occupancy_model(device)
    data = collect(teacher, args.train, args.tokens_per_case, device)
    for ratio in (0.125, 0.25):
        path = args.output / f"local-ffn-{ratio}.pth"
        if path.exists():
            continue
        student = copy.deepcopy(teacher)
        with torch.no_grad():
            prune_local_ffn(student, ratio)
        for i, (layer, dataset) in enumerate(zip(local_ffns(student), data)):
            before, after = train_layer(layer, dataset, args.epochs, device)
            print(f"Prune {ratio:.1%}, FFN {i + 1}, tokens {len(dataset[0])}: MSE {before:.6g} -> {after:.6g}",
                  flush=True)
        temp = path.with_suffix(".tmp")
        torch.save({
            "ratio": ratio, "state_dict": student.cpu().state_dict(),
            "teacher_train_views": [path.parent.name for path in args.train],
        }, temp)
        temp.replace(path)


if __name__ == "__main__":
    main()
