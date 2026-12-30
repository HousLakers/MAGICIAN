"""Regress pruned local FFN outputs to the original FFNs on captured views."""
import argparse
import copy
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

from preflight import load_occupancy_model
from replay import pruned_pair


def local_ffns(model):
    return [encoder.ff for transformer in model.local_transformers for encoder in transformer.encoders]


@torch.no_grad()
def activation_importance(layer, features):
    total = torch.zeros(layer.linear1.out_features, device=features.device)
    for batch in features.split(1024):
        total += layer.nonlinear(layer.linear1(batch)).abs().sum(dim=0)
    return total / len(features) * layer.linear2.weight.norm(dim=0)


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


def save_checkpoint(path, student, ratio, args, distilled):
    temp = path.with_suffix(".tmp")
    torch.save({
        "ratio": ratio,
        "state_dict": {key: tensor.detach().cpu() for key, tensor in student.state_dict().items()},
        "teacher_train_views": [path.parent.name for path in args.train],
        "importance": args.importance,
        "distilled": distilled,
    }, temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--tokens-per-case", type=int, default=512)
    parser.add_argument("--ratios", type=float, nargs="+", choices=(0.125, 0.25), default=(0.125, 0.25))
    parser.add_argument("--importance", choices=("weight", "activation"), default="weight")
    parser.add_argument("--save-untrained", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    teacher = load_occupancy_model(device)
    data = collect(teacher, args.train, args.tokens_per_case, device)
    for ratio in args.ratios:
        path = args.output / f"local-ffn-{ratio}.pth"
        if path.exists():
            continue
        student = copy.deepcopy(teacher)
        layers = local_ffns(student)
        with torch.no_grad():
            for layer, (features, _) in zip(layers, data):
                scores = activation_importance(layer, features) if args.importance == "activation" else None
                layer.linear1, layer.linear2 = pruned_pair(layer.linear1, layer.linear2, ratio,
                                                           masked=False, scores=scores)
        if args.save_untrained:
            save_checkpoint(args.output / f"local-ffn-{ratio}-untrained.pth", student, ratio, args, distilled=False)
        for i, (layer, dataset) in enumerate(zip(layers, data)):
            before, after = train_layer(layer, dataset, args.epochs, device)
            print(f"Prune {ratio:.1%}, FFN {i + 1}, tokens {len(dataset[0])}: MSE {before:.6g} -> {after:.6g}",
                  flush=True)
        save_checkpoint(path, student, ratio, args, distilled=True)


if __name__ == "__main__":
    main()
