"""Prepare same-query teacher targets and analytic geometry samples."""
from contextlib import ExitStack
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from model import geometry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "single_view_optimization"))
from preflight import load_occupancy_model


@torch.inference_mode()
def prepare_view(teacher, path, limit, device):
    cases = torch.load(path, map_location="cpu", weights_only=True)
    total = sum(case[1].shape[1] for case in cases)
    selected = torch.randperm(total, generator=torch.Generator().manual_seed(17))[:limit].sort().values
    rows = []
    first = 0
    for pc, x, harmonics in cases:
        count = x.shape[1]
        indices = selected[(selected >= first) & (selected < first + count)] - first
        first += count
        if not len(indices):
            continue
        neighborhoods = []
        features = []
        with ExitStack() as stack:
            for transform in teacher.local_transformers:
                hook = transform.register_forward_pre_hook(lambda layer, args: neighborhoods.append(args[0][:, :8]))
                stack.callback(hook.remove)
            hook = teacher.linear1.register_forward_pre_hook(lambda layer, args: features.append(args[0]))
            stack.callback(hook.remove)
            torch.manual_seed(9)
            prediction = teacher(pc.to(device), x[:, indices].to(device), harmonics[:, indices].to(device))
        merged = features[0].reshape(-1, teacher.linear1.in_features)
        fixed = F.linear(merged[:, :512], teacher.linear1.weight[:, :512], teacher.linear1.bias)
        fixed += F.linear(merged[:, 1280:], teacher.linear1.weight[:, 1280:])
        offsets = torch.stack(neighborhoods, dim=1)
        rows.append({"offsets": offsets.cpu(), "geometry": geometry(offsets).cpu(),
                     "fixed": fixed.cpu(), "target": prediction.reshape(-1, 1).cpu(),
                     "query": x[0, indices].cpu()})
    return {key: torch.cat([row[key] for row in rows]) for key in rows[0]}


def analytic_shapes(seed, count, device):
    generator = torch.Generator(device=device).manual_seed(seed)
    radius = torch.rand(count, 1, generator=generator, device=device) * 0.4 + 0.6
    direction = torch.randn(count, 3, generator=generator, device=device) * 0.1
    direction[:, 2] += 1
    direction = F.normalize(direction, dim=-1)
    query = direction * (radius + (torch.rand(count, 1, generator=generator, device=device) - 0.5) * 0.6)
    noise = torch.randn(count, 3, 8, 3, generator=generator, device=device)
    points = F.normalize(direction[:, None, None] + noise * 0.15, dim=-1) * radius[:, None, None]
    sphere = torch.arange(count, device=device) % 2 == 0
    offsets = points - query[:, None, None]
    labels = query.norm(dim=-1, keepdim=True) <= radius
    plane = noise * 0.12
    plane[..., 2] = -query[:, None, 2:] + radius[:, None, :]
    offsets[~sphere] = plane[~sphere]
    labels[~sphere] = query[~sphere, 2:] <= radius[~sphere]
    return offsets, labels.float()
