"""Record a real, independent view and time the original occupancy pipeline."""
import argparse
import ast
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from preflight import ROOT, load_occupancy_model
from replay import configure
from macarons.testers.magician_planning import (
    apply_perfect_depth_simple,
    load_current_frame_perfect_depth,
    setup_test_camera,
)
from macarons.utility.CustomDataset import SceneDataset
from macarons.utility import macarons_utils as mapping


def make_scene(params, settings, device, proxy):
    scene = settings.scene
    result = mapping.Scene(
        x_min=scene.x_min, x_max=scene.x_max, grid_l=scene.grid_l,
        grid_w=scene.grid_w, grid_h=scene.grid_h,
        cell_capacity=params.proxy_cell_capacity if proxy else params.surface_cell_capacity,
        cell_resolution=params.proxy_cell_resolution if proxy else None,
        n_proxy_points=params.n_proxy_points, device=device,
        view_state_n_elev=params.view_state_n_elev,
        view_state_n_azim=params.view_state_n_azim, feature_dim=1,
        mirrored_scene=False, score_threshold=params.score_threshold if proxy else None,
    )
    if proxy:
        result.initialize_proxy_points()
    return result


def prepare_view(params, settings, camera, frame, device):
    surface = make_scene(params, settings, device, proxy=False)
    proxy = make_scene(params, settings, device, proxy=True)
    depth, mask, error_mask, r, t = apply_perfect_depth_simple(frame, device)
    fov = camera.get_fov_camera_from_RT(R_cam=r, T_cam=t)
    camera.fov_camera_0 = camera.fov_camera
    points, _ = camera.compute_partial_point_cloud(
        depth=depth, mask=(mask * error_mask).bool(), images=frame["rgb"],
        fov_cameras=fov, gathering_factor=params.gathering_factor * 2,
        fov_range=params.sensor_range,
    )
    surface.fill_cells(points, features=torch.zeros(len(points), 1, device=device))
    surface.set_all_features_to_value(value=1.0)
    candidates, in_view = camera.get_points_in_fov(
        proxy.proxy_points, return_mask=True, fov_camera=None, fov_range=params.sensor_range,
    )
    if in_view.any():
        distances = camera.get_signed_distance_to_depth_maps(
            pts=candidates, depth_maps=depth, mask=mask, fov_camera=None,
        )
        proxy.fill_cells(candidates, features=proxy.get_proxy_indices_from_mask(in_view).view(-1, 1))
        proxy.update_proxy_view_states(
            camera, in_view, signed_distances=distances,
            distance_to_surface=None, X_cam=fov.get_camera_center(),
        )
        proxy.update_proxy_supervision_occ(in_view, distances, tol=params.carving_tolerance)
        proxy.update_proxy_out_of_field(in_view)
    return surface, proxy, len(points)


def seed_view():
    random.seed(9)
    np.random.seed(9)
    torch.manual_seed(9)


def load_reference_field(commit):
    path = "macarons/utility/macarons_utils.py"
    source = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT, text=True)
    tree = ast.parse(source)
    name = "compute_scene_occupancy_probability_field"
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    local_symbols = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), f"{commit}:{path}", "exec"),
         vars(mapping), local_symbols)
    return local_symbols[name]


def verify_field(reference, current, model, params, camera, surface, proxy, device):
    def predict(mode, partial_point_cloud, proxy_points, view_harmonics):
        return model(partial_point_cloud, proxy_points, view_harmonics)

    checks = []
    for use_mask, use_supervision in ((True, False), (False, False), (True, True)):
        incoming = proxy.proxy_proba.clone()
        cpu_rng = torch.random.get_rng_state()
        gpu_rng = torch.cuda.get_rng_state()
        kwargs = {
            "use_supervision_occ_mask": use_mask,
            "use_supervision_occ_instead_of_predicted": use_supervision,
        }
        expected = reference(params, predict, camera, surface, proxy, device, **kwargs)
        expected_state = proxy.proxy_proba.clone()
        proxy.proxy_proba.copy_(incoming)
        torch.random.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng)
        actual = current(params, predict, camera, surface, proxy, device, **kwargs)
        equal = [torch.equal(a, b) for a, b in zip(expected, actual)]
        equal.append(torch.equal(expected_state, proxy.proxy_proba))
        if not all(equal):
            raise RuntimeError(f"Field regression: mask={use_mask}, supervision={use_supervision}, equal={equal}")
        checks.append({"mask": use_mask, "supervision": use_supervision, "bitwise_equal": True})
        proxy.proxy_proba.copy_(incoming)
        del expected, actual
    return checks


def run(args):
    device = torch.device("cuda:0")
    out = args.output
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "imgs").mkdir(exist_ok=True)
    params = mapping.load_params(str(args.config))
    record = SceneDataset(str(args.dataset), [args.scene])[0]
    settings = mapping.Settings(record["settings"], device, params.scene_scale_factor)
    field = mapping.compute_scene_occupancy_probability_field
    reference = load_reference_field(args.field_reference) if args.field_reference else None
    if args.run_reference:
        if reference is None:
            raise ValueError("--run-reference requires --field-reference")
        field = reference
    model = load_occupancy_model(device)
    torch.set_float32_matmul_precision("highest")
    dtype = configure(model, args.mode, out / "field_variant.json")
    print("Loading scene", args.scene, flush=True)
    mesh = mapping.load_scene(
        str(args.dataset / args.scene / record["obj_name"]), params.scene_scale_factor, device,
    )
    camera = setup_test_camera(
        params, mesh, None, settings.camera.start_positions[args.view], settings,
        device, str(out / "frames"),
    )
    frame = load_current_frame_perfect_depth(camera, device)
    del mesh
    torch.cuda.empty_cache()
    print("Depth captured", args.scene, args.view, flush=True)
    cases = []
    timings = []
    checks = []
    original_chunking = mapping.compute_occupancy_probability

    def chunking(*positional, **keywords):
        keywords["max_points_per_pass"] = args.chunk
        return original_chunking(*positional, **keywords)

    mapping.compute_occupancy_probability = chunking
    try:
        for index in range(args.repeats + 2):
            seed_view()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            surface, proxy, observed_count = prepare_view(params, settings, camera, frame, device)
            torch.cuda.synchronize()
            prepared = time.perf_counter()
            events = []
            start_collecting = index == args.repeats + 1

            def predict(mode, partial_point_cloud, proxy_points, view_harmonics):
                if start_collecting:
                    if not args.skip_record:
                        cases.append(tuple(t.cpu() for t in (
                            partial_point_cloud, proxy_points, view_harmonics,
                        )))
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                    result = model(partial_point_cloud, proxy_points, view_harmonics)
                result = result.float()
                end.record()
                events.append((begin, end, proxy_points.shape[1]))
                return result

            _, _, scores = field(
                params, predict, camera, surface, proxy, device,
            )
            torch.cuda.synchronize()
            ended = time.perf_counter()
            row = {
                "prepare_ms": (prepared - started) * 1000,
                "field_ms": (ended - prepared) * 1000,
                "frame_ms": (ended - started) * 1000,
                "network_ms": sum(a.elapsed_time(b) for a, b, _ in events),
                "network_queries": sum(n for _, _, n in events),
                "batches": len(events),
                "returned_points": scores.numel(),
                "occupied_points": int((scores > 0.5).sum().item()),
                "observed_points": observed_count,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            }
            del scores
            if index == args.repeats + 1 and reference is not None and not args.run_reference:
                checks = verify_field(reference, field, model, params, camera, surface, proxy, device)
            del surface, proxy
            if not events:
                print("No network queries at this view; select a different camera.", flush=True)
                raise SystemExit(3)
            if 0 < index <= args.repeats:
                timings.append(row)
            print(json.dumps(row), flush=True)
    finally:
        mapping.compute_occupancy_probability = original_chunking
    if not args.skip_record:
        torch.save(cases, out / "queries.pt")
    (out / "frame_baseline.json").write_text(json.dumps({
        "scene": args.scene, "view": args.view, "mode": args.mode,
        "chunk_size": args.chunk, "timed_repeats": timings,
        "reference_checks": checks,
        "case_shapes": [[list(t.shape) for t in case] for case in cases],
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--view", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/macarons/step4_e02_capture_training.json")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--field-reference")
    parser.add_argument("--run-reference", action="store_true")
    parser.add_argument("--mode", default="fp32")
    parser.add_argument("--skip-record", action="store_true")
    parser.add_argument("--chunk", type=int, default=20000)
    with torch.inference_mode():
        run(parser.parse_args())
