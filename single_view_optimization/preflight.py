"""Check the single-view benchmark's local GPU and trained occupancy weights."""

import sys
from pathlib import Path

import numpy as np
import pytorch3d
import torch
from pytorch3d.renderer.mesh.rasterize_meshes import rasterize_meshes
from pytorch3d.structures import Meshes


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from macarons.networks.SconeOcc import SconeOcc


def load_occupancy_model(device):
    checkpoint_path = ROOT / "weights/macarons/trained_macarons.pth"
    numpy_metadata_types = [
        np.core.multiarray.scalar,
        np.dtype,
        type(np.dtype("float32")),
        type(np.dtype("float64")),
    ]
    with torch.serialization.safe_globals(numpy_metadata_types):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    weights = {}
    for key, tensor in checkpoint["model_state_dict"]["scone"].items():
        key = key.removeprefix("module.")
        if key.startswith("occupancy."):
            weights[key.removeprefix("occupancy.")] = tensor
    model = SconeOcc().to(device).eval()
    model.load_state_dict(weights, strict=True)
    print(f"Occupancy checkpoint strictly loaded, epoch {checkpoint['epoch']}")
    return model


def main():
    device = torch.device("cuda:0")
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}")
    print(f"PyTorch3D {pytorch3d.__version__}, NumPy {np.__version__}")
    print(f"GPU {torch.cuda.get_device_name(device)}")
    print(f"BF16 support: {torch.cuda.is_bf16_supported()}")

    model = load_occupancy_model(device)

    torch.manual_seed(9)
    with torch.inference_mode():
        pc = torch.rand(1, 256, 3, device=device)
        x = torch.rand(1, 32, 3, device=device)
        harmonics = torch.rand(1, 32, 64, device=device)
        scores = model(pc, x, harmonics)
        if scores.shape != (1, 32, 1) or not torch.isfinite(scores).all():
            raise RuntimeError("Occupancy forward returned an invalid output")
        print(f"Occupancy CUDA forward passed: {tuple(scores.shape)}")

        vertices = torch.tensor(
            [[-0.6, -0.6, 1.0], [0.6, -0.6, 1.0], [0.0, 0.6, 1.0]], device=device
        )
        faces = torch.tensor([[0, 1, 2]], device=device)
        mesh = Meshes(verts=[vertices], faces=[faces])
        face_indices, _, _, _ = rasterize_meshes(mesh, image_size=16, faces_per_pixel=1)
        if not (face_indices >= 0).any():
            raise RuntimeError("CUDA rasterization did not render the test triangle")
        print("PyTorch3D CUDA mesh rasterization passed")


if __name__ == "__main__":
    main()
