"""Fit wider variants using the same samples and training budgets as small16."""
import argparse
import copy
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "small16"))
from data import load_occupancy_model
from model import SmallOccupation, geometry
from run import fit, synthetic_data, to_device


def descriptors(offsets, original, width):
    centered = offsets - offsets.mean(-2, keepdim=True)
    cov = centered.transpose(-1, -2) @ centered / offsets.shape[-2]
    cov = cov / cov.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-12)[..., None, None]
    count = offsets.shape[-2]
    distances = torch.cdist(offsets, offsets)
    off_diagonal = distances.masked_fill(torch.eye(count, device=offsets.device, dtype=torch.bool), torch.inf)
    nearest = off_diagonal.topk(3, largest=False).values
    cov_components = torch.stack([cov[..., i, j] for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))], -1)
    extras = (
        cov_components.unsqueeze(-2).expand(*offsets.shape[:-1], 6), centered, nearest,
        distances.mean(-1, keepdim=True), distances.amax(-1, keepdim=True),
        offsets[..., :2].norm(dim=-1, keepdim=True), original[..., 8:9] - original[..., 10:11],
    )
    combined = torch.cat((original, *extras), dim=-1)
    if width == 32:
        return combined
    order = offsets.norm(dim=-1).argsort(dim=-1, stable=True)
    ordered = offsets.gather(-2, order.unsqueeze(-1).expand_as(offsets))
    neighborhood = ordered.flatten(-2).unsqueeze(-2).expand(*offsets.shape[:-1], 24)
    ordered_distances = distances.gather(-1, order.unsqueeze(-2).expand_as(distances))
    return torch.cat((combined, neighborhood, ordered_distances), -1)


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, qk, value = (config[key] for key in ("width", "qk", "value"))
        self.heads = config["heads"]
        self.sizes = (qk, qk, value)
        self.qkv = nn.Linear(width, sum(self.sizes))
        self.out = nn.Linear(value, width)
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.zeros_(self.qkv.bias)
        nn.init.zeros_(self.out.bias)

    def forward(self, points, inspect=False):
        q, k, v = (part.unflatten(-1, (self.heads, -1)).transpose(1, 2)
                   for part in self.qkv(points).split(self.sizes, dim=-1))
        weights = None
        if inspect:
            weights = (q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5).softmax(-1)
            output = weights @ v
        else:
            output = F.scaled_dot_product_attention(q, k, v)
        return self.out(output.transpose(1, 2).flatten(-2)), weights


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["width"]
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.attention = Attention(config)
        hidden = config["ffn_hidden"]
        self.ffn = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, points, inspect=False):
        update, weights = self.attention(self.norm1(points), inspect)
        points = points + update
        return points + self.ffn(self.norm2(points)), weights


class Scale(nn.Module):
    def __init__(self, config, predefined):
        super().__init__()
        width = config["width"]
        self.embedding = None if predefined else nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, width))
        self.blocks = nn.ModuleList(Block(config) for _ in range(2))
        self.norm = nn.LayerNorm(width)
        self.adapter = nn.Linear(2 * width, 256)

    def forward(self, offsets, prescribed, inspect=False, mask=None):
        points = prescribed if self.embedding is None else self.embedding(offsets)
        initial = points
        maps = []
        for block in self.blocks:
            points, weights = block(points, inspect)
            if inspect:
                maps.append(weights)
        encoded = self.norm(points)
        return self.adapter(torch.cat((encoded.amax(-2), encoded.mean(-2)), dim=-1)), (initial, encoded, maps)


class Student(SmallOccupation):
    def __init__(self, config, teacher, predefined, samples):
        axes = (0, 1, 2)
        super().__init__(copy.deepcopy(teacher), predefined, samples.mean(axes),
                         samples.std(axes, unbiased=False).clamp_min(1e-5))
        self.width = config["width"]
        self.scales = nn.ModuleList(Scale(config, predefined) for _ in range(3))

    def forward(self, offsets, fixed, features=None, inspect=False, mask=None):
        if self.predefined and features is None:
            features = descriptors(offsets, geometry(offsets), self.width)
        return super().forward(offsets, fixed, features, inspect=inspect, mask=mask)


def save(path, model, config):
    temp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "predefined": model.predefined, "config": config}, temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    args.output.mkdir(exist_ok=True, parents=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    teacher = load_occupancy_model(device)
    train_views = ("bridge-1", "pantheon-0")
    sources = [torch.load(args.output / f"cache-{view}-12000.pt", weights_only=True) for view in train_views]
    real = to_device({key: torch.cat([view[key] for view in sources]) for key in sources[0]}, device)
    synthetic = synthetic_data(41, 8192, device)
    print(f"Config {config}, real training queries {len(real['target'])}", flush=True)
    for data in (synthetic, real):
        data["geometry"] = descriptors(data["offsets"], data["geometry"], config["width"])
        assert data["geometry"].shape[-2:] == (8, config["width"])
        assert torch.isfinite(data["geometry"]).all()
    for name, predefined in (("learned", False), ("geometry", True)):
        for stage, data, epochs in (("synthetic", synthetic, 30), ("real", real, 55)):
            path = args.output / f"{name}-{stage}.pth"
            if path.exists():
                print(f"Using completed checkpoint {path.name}", flush=True)
                continue
            torch.manual_seed(23)
            student = Student(config, teacher, predefined, data["geometry"]).to(device)
            if stage == "synthetic":
                student.local_weights = nn.Parameter(torch.randn_like(student.local_weights) * 0.02)
                student.tail = nn.Sequential(nn.Linear(512, 1), nn.Sigmoid()).to(device)
            inputs = [data[key][:2] for key in ("offsets", "fixed", "geometry")]
            with torch.no_grad():
                prediction, traces = student(*inputs, inspect=True)
                fast, _ = student(*inputs)
                torch.testing.assert_close(prediction, fast, rtol=1e-4, atol=1e-5)
                assert traces[0][2][0].shape == (2, 4, 8, 8)
            print(f"Training {name} on {stage} for {epochs} epochs", flush=True)
            fit(student, data, epochs, device)
            if not all(torch.isfinite(p).all() for p in student.parameters()):
                raise RuntimeError(f"Nonfinite checkpoint for {name}/{stage}")
            save(path, student, config)
            print(f"Completed {path.name}", flush=True)


if __name__ == "__main__":
    main()
