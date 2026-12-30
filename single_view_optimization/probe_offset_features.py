"""Compare raw offset and learned feature channels in local point embeddings."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import torch

from preflight import load_occupancy_model


def predictions(model, cases, device, channels=None):
    def mask_embedding(module, inputs, output):
        result = output.clone()
        result[..., channels] = 0
        return result

    scores = []
    with ExitStack() as stack:
        if channels is not None:
            for transformer in model.local_transformers:
                handle = transformer.embedding.register_forward_hook(mask_embedding)
                stack.callback(handle.remove)
        for case in cases:
            torch.manual_seed(9)
            scores.append(model(*(tensor.to(device) for tensor in case)).reshape(-1).cpu())
    return torch.cat(scores)


def main(args):
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    model = load_occupancy_model(device)
    raw_dimensions = model.pts_dim
    embedded_width = model.pts_embedding_dim
    learned_width = embedded_width - raw_dimensions
    if not model.local_transformers[0].embedding.concatenate_input:
        raise ValueError("This comparison needs an embedding that appends the input coordinates")
    rng = torch.Generator().manual_seed(73)
    learned_groups = torch.randperm(learned_width, generator=rng)[:15].reshape(5, 3).tolist()
    groups = [("raw_offset", list(range(learned_width, embedded_width)))]
    groups.extend((f"learned_{i + 1}", channels) for i, channels in enumerate(learned_groups))
    rows = []
    for path in args.queries:
        cases = torch.load(path, weights_only=True, map_location="cpu")
        reference = predictions(model, cases, device)
        occupied = reference > 0.5
        for name, channels in groups:
            actual = predictions(model, cases, device, channels=channels)
            flips = (actual > 0.5) != occupied
            near_threshold = (reference - 0.5).abs() <= 0.05
            row = {
                "view": path.parent.name,
                "group": name,
                "zeroed_channels": channels,
                "queries": reference.numel(),
                "score_mae": (reference - actual).abs().mean().item(),
                "threshold_flip_fraction": flips.float().mean().item(),
                "near_threshold_queries": near_threshold.sum().item(),
                "near_threshold_flip_fraction": (
                    flips[near_threshold].float().mean().item() if near_threshold.any() else None
                ),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    with torch.inference_mode():
        main(parser.parse_args())
