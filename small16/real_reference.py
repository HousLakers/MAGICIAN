"""Evaluate full single-frame inference and independently rendered depth evidence."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from data import ROOT, load_occupancy_model
from model import SmallOccupation

from capture import prepare_view, seed_view
from macarons.testers.magician_planning import load_current_frame_perfect_depth, setup_test_camera
from macarons.utility import macarons_utils as mapping
from macarons.utility.CustomDataset import SceneDataset
from macarons.utility.utils import get_knn_points

SCENES = (
    ("step4_e02_capture", "neuschwanstein", 0, 1),
    ("Macarons++", "eiffel", 1, 2),
)


def live_inputs(teacher, pc, x, harmonics):
    n = pc.shape[1]
    chosen = pc[:, torch.randperm(n)[:teacher.seq_len]]
    field = teacher.global_transformer(chosen).unsqueeze(1).expand(-1, x.shape[1], -1)
    x_features = teacher.x_embedding(x)
    weight = teacher.linear1.weight
    fixed = F.linear(field, weight[:, :512], teacher.linear1.bias)
    fixed += F.linear(torch.cat((x_features, harmonics), -1), weight[:, 1280:])
    factor = int((n / (teacher.k_for_knn * 8)) ** 0.5) or 2
    neighbors = []
    cloud = pc
    for scale in range(3):
        local, _, _ = get_knn_points(x, cloud, 8)
        neighbors.append((local - x.unsqueeze(2)).reshape(-1, 8, 3))
        if scale < 2:
            size = cloud.shape[1]
            cloud = cloud[:, torch.randperm(size)[:max(8, size // factor)]]
    return torch.stack(neighbors, dim=1), fixed.reshape(-1, 512)


def capture_camera(params, settings, mesh, pose, device, output):
    frames = output / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    (output / "imgs").mkdir(exist_ok=True)
    camera = setup_test_camera(params, mesh, None, pose, settings, device, str(frames))
    return camera, load_current_frame_perfect_depth(camera, device)


def reference_flags(points, camera, fov, depth):
    projected = fov.get_full_projection_transform().transform_points(points)
    extent = -min(camera.image_height, camera.image_width)
    grid = projected[..., :2] * points.new_tensor([extent / camera.image_width, extent / camera.image_height])
    z = fov.get_world_to_view_transform().transform_points(points)[..., 2]
    zbuf = F.grid_sample(depth.permute(0, 3, 1, 2), grid.reshape(1, -1, 1, 2),
                         mode="nearest", align_corners=False).reshape(-1)
    valid = (grid.abs() < 1).all(-1) & (z > 0) & (zbuf > 0)
    tolerance = 0.35
    distance = z - zbuf
    surface = valid & (distance.abs() <= tolerance)
    free = valid & (distance < -2 * tolerance)
    return surface, free


def loop_scene(teacher, students, config, location, scene, index, heldout, output, device, repeats):
    source = ROOT / "data" / location
    record = SceneDataset(str(source), [scene])[0]
    params = mapping.load_params(str(config))
    settings = mapping.Settings(record["settings"], device, params.scene_scale_factor)
    mesh = mapping.load_scene(str(source / scene / record["obj_name"]), params.scene_scale_factor, device)
    camera, frame = capture_camera(params, settings, mesh, settings.camera.start_positions[index],
                                   device, output / scene / "observed")
    heldout_settings = settings
    if scene == "neuschwanstein":
        full = json.loads((ROOT / "data/neuschwanstein-holdout-settings.json").read_text())
        heldout_settings = mapping.Settings(full, device, params.scene_scale_factor)
    heldout_camera, heldout_frame = capture_camera(
        params, heldout_settings, mesh, heldout_settings.camera.start_positions[heldout],
        device, output / scene / "heldout",
    )
    references = [(heldout_camera.fov_camera, heldout_frame["zbuf"])]
    observed = camera.fov_camera
    for delta in ((0.30, 0, 0), (-0.30, 0, 0), (0, 0.25, 0)):
        fov = observed.clone()
        fov.T = observed.T + observed.T.new_tensor(delta).view(1, 3)
        _, depth = camera.capture_image(mesh, fov_camera=fov, save_frame=False)
        references.append((fov, depth))
    del mesh
    rows = {}
    for name, model in {"teacher": None, **students}.items():
        times, memory = [], []
        for repetition in range(repeats + 1):
            seed_view()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            surface, proxy, _ = prepare_view(params, settings, camera, frame, device)
            predicted_queries = 0

            def predict(mode, partial_point_cloud, proxy_points, view_harmonics):
                nonlocal predicted_queries
                predicted_queries += proxy_points.shape[1]
                if model is None:
                    return teacher(partial_point_cloud, proxy_points, view_harmonics)
                offsets, fixed = live_inputs(teacher, partial_point_cloud, proxy_points, view_harmonics)
                return model(offsets, fixed)[0].reshape(1, -1, 1)

            points, harmonics, scores = mapping.compute_scene_occupancy_probability_field(
                params, predict, camera, surface, proxy, device
            )
            torch.cuda.synchronize()
            if repetition:
                times.append((time.perf_counter() - started) * 1000)
                memory.append(torch.cuda.max_memory_allocated() / 2**20)
            if repetition == repeats:
                flags = [reference_flags(points[:predicted_queries], camera, fov, depth)
                         for fov, depth in references]
                near, free = (torch.stack([flag[i] for flag in flags]).any(0) for i in range(2))
                conflicting = near & free
                near, free = near & ~conflicting, free & ~conflicting
                judged = scores[:predicted_queries, 0] > 0.5
                rows[name] = {
                    "queries": predicted_queries, "frame_p50_ms": sorted(times)[len(times) // 2],
                    "frame_p95_ms": max(times), "peak_mib": max(memory),
                    "surface_samples": int(near.sum()), "free_samples": int(free.sum()),
                    "ambiguous_samples": int(conflicting.sum()),
                    "surface_recall": float(judged[near].float().mean()) if near.any() else None,
                    "free_specificity": float((~judged[free]).float().mean()) if free.any() else None,
                }
            del surface, proxy, points, harmonics, scores
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    device = torch.device("cuda")
    teacher = load_occupancy_model(device)
    students = {}
    for name in ("learned", "geometry"):
        state = torch.load(args.output / f"{name}.pth", map_location=device, weights_only=True)
        data = state["model"]
        student = SmallOccupation(teacher, state["predefined"], data["mean"], data["std"]).to(device).eval()
        student.load_state_dict(data, strict=True)
        students[name] = student
    config = ROOT / "configs/macarons/step4_e02_capture_training.json"
    results = {}
    for location, scene, observed, heldout in SCENES:
        results[scene] = loop_scene(teacher, students, config, location, scene, observed, heldout,
                                   args.output, device, args.repeats)
        (args.output / "scene-reference.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print(json.dumps({scene: results[scene]}), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
