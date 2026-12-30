"""Small local point encoders with an explicit 16-channel interface."""
import torch
from torch import nn


CONCEPTS = (
    "Offset X", "Offset Y", "Offset Z", "Distance to query",
    "Distance rank", "Distance to centroid", "Distance to fitted plane", "Closest other neighbor",
    "Largest variance share", "Middle variance share", "Smallest variance share",
    "Linearity", "Planarity", "Query distance to plane", "Neighborhood radius", "Mean query distance",
)


def geometry(offsets):
    count = offsets.shape[-2]
    radius = offsets.norm(dim=-1)
    ranks = radius.argsort().argsort().to(offsets.dtype) / (count - 1)
    centroid = offsets.mean(dim=-2, keepdim=True)
    centered = offsets - centroid
    cov = centered.transpose(-1, -2) @ centered / count
    values, vectors = torch.linalg.eigh(cov)
    values = values.clamp_min(0).flip(-1)
    normal = vectors[..., 0]
    valid_plane = values[..., 1] > 1e-8 * values[..., 0].clamp_min(1e-8)
    normal = normal * valid_plane.unsqueeze(-1)
    point_plane = (centered * normal.unsqueeze(-2)).sum(-1).abs()
    query_plane = (centroid.squeeze(-2) * normal).sum(-1).abs()
    pairwise = torch.cdist(offsets, offsets)
    diagonal = torch.eye(count, device=offsets.device, dtype=torch.bool)
    nearest = pairwise.masked_fill(diagonal, torch.inf).amin(-1)
    energy = values.sum(-1).clamp_min(1e-12)
    largest, middle, smallest = values.unbind(-1)
    scale = largest.clamp_min(1e-12)

    def per_point(value):
        return value.unsqueeze(-1).expand_as(radius)

    return torch.stack((
        *offsets.unbind(-1), radius, ranks, centered.norm(dim=-1), point_plane, nearest,
        *(per_point(value / energy) for value in values.unbind(-1)),
        per_point((largest - middle) / scale), per_point((middle - smallest) / scale),
        per_point(query_plane), per_point(radius.amax(-1)), per_point(radius.mean(-1)),
    ), dim=-1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(16)
        self.attention = nn.MultiheadAttention(16, 2, batch_first=True)
        self.norm2 = nn.LayerNorm(16)
        self.ffn = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16))

    def forward(self, points, inspect=False):
        normed = self.norm1(points)
        update, attention = self.attention(normed, normed, normed, need_weights=inspect,
                                           average_attn_weights=False)
        points = points + update
        return points + self.ffn(self.norm2(points)), attention


class ScaleEncoder(nn.Module):
    def __init__(self, predefined):
        super().__init__()
        self.embedding = None if predefined else nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 16))
        self.blocks = nn.ModuleList([Block(), Block()])
        self.output_norm = nn.LayerNorm(16)
        self.adapter = nn.Linear(32, 256)

    def forward(self, offsets, descriptors, inspect=False, mask=None):
        points = descriptors if self.embedding is None else self.embedding(offsets)
        if mask is not None and mask[0] == "input":
            points = points.clone()
            points[..., mask[1]] = 0
        initial = points
        weights = []
        for block in self.blocks:
            points, attention = block(points, inspect)
            if inspect:
                weights.append(attention)
        encoded = self.output_norm(points)
        if mask is not None and mask[0] == "encoded":
            encoded = encoded.clone()
            encoded[..., mask[1]] = 0
        pooled = torch.cat((encoded.amax(-2), encoded.mean(-2)), dim=-1)
        return self.adapter(pooled), (initial, encoded, weights)


class SmallOccupation(nn.Module):
    def __init__(self, teacher, predefined, mean, std):
        super().__init__()
        self.predefined = predefined
        self.scales = nn.ModuleList([ScaleEncoder(predefined) for _ in range(3)])
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.register_buffer("local_weights", teacher.linear1.weight[:, 512:1280].detach().clone())
        self.tail = nn.Sequential(nn.GELU(), teacher.linear2, nn.GELU(), teacher.linear3, nn.GELU())
        self.tail.requires_grad_(False)

    def forward(self, offsets, fixed, descriptors=None, inspect=False, mask=None):
        if self.predefined:
            if descriptors is None:
                descriptors = geometry(offsets)
            descriptors = (descriptors - self.mean) / self.std
        features = []
        traces = []
        for scale, encoder in enumerate(self.scales):
            scaled = descriptors[:, scale] if self.predefined else None
            active_mask = mask[1:] if mask is not None and mask[0] == scale else None
            feature, trace = encoder(offsets[:, scale], scaled, inspect=inspect, mask=active_mask)
            features.append(feature)
            if inspect:
                traces.append(trace)
        activation = fixed + torch.nn.functional.linear(torch.cat(features, dim=-1), self.local_weights)
        return self.tail(activation), traces
