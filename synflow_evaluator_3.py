import os
import glob
import time
import torch
import torch.nn as nn
from typing import List

from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ScaleIntensityRanged, Resized, EnsureTyped
)

# Import GPU utility and Supernet from Steps 1 & 2
from load_bioclip_1 import get_gpu_device, load_and_inflate_bioclip_backbone
from supernet_assembling_2 import RealBioCLIP2MedSAM2Supernet


class SynFlowEvaluator:
    """
    GPU-accelerated SynFlow Zero-Cost Proxy Evaluator for the GTX 1650 Ti.
    Ranks candidate sub-network topologies (adapter_mask + decoder_depth)
    in milliseconds without training updates.
    """
    def __init__(self, supernet: nn.Module, device: torch.device):
        self.supernet = supernet.to(device)
        self.device = device

    @torch.no_grad()
    def _linearize_weights(self) -> dict:
        """
        Temporarily converts all trainable parameters to absolute values so
        opposing weight signs do not cancel gradient flow during SynFlow.
        """
        signs = {}
        for name, param in self.supernet.named_parameters():
            if param.requires_grad:
                signs[name] = torch.sign(param.data)
                param.data.abs_()
        return signs

    @torch.no_grad()
    def _restore_weights(self, signs: dict):
        """Restores original parameter signs after SynFlow scoring."""
        for name, param in self.supernet.named_parameters():
            if name in signs:
                param.data.mul_(signs[name])

    def compute_score(
        self,
        real_3d_batch: torch.Tensor,
        adapter_mask: List[int],
        decoder_depth: int
    ) -> float:
        """
        Computes the SynFlow score for a candidate chromosome on the GTX 1650 Ti.
        """
        self.supernet.eval()
        self.supernet.zero_grad(set_to_none=True)

        # 1. Linearize trainable weights to positive magnitudes
        signs = self._linearize_weights()

        try:
            # 2. Construct all-ones input matching the real 3D scan tensor geometry
            input_ones = torch.ones_like(
                real_3d_batch,
                dtype=torch.float32,
                device=self.device,
                requires_grad=False
            )

            # 3. Forward pass in FP32 to prevent product overflow across layers
            logits = self.supernet(
                x_3d=input_ones,
                adapter_mask=adapter_mask,
                decoder_depth=decoder_depth
            )

            # 4. SynFlow objective: sum of output logits
            loss = torch.sum(logits)

            # 5. Backward pass to compute synaptic saliency gradients
            loss.backward()

            # 6. Aggregate SynFlow score: sum(|theta * dL/dtheta|)
            synflow_score = 0.0
            with torch.no_grad():
                for name, param in self.supernet.named_parameters():
                    if param.requires_grad and param.grad is not None:
                        metric = torch.sum(torch.abs(param.data * param.grad))
                        synflow_score += metric.item()

        finally:
            # 7. Always restore original signs and free gradients/VRAM
            self._restore_weights(signs)
            self.supernet.zero_grad(set_to_none=True)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        return synflow_score


def load_real_calibration_scan(
    data_dir: str = "./data/Task09_Spleen",
    device: torch.device = torch.device("cpu")
) -> torch.Tensor:
    """
    Loads an actual 3D NIfTI CT volume from Task09_Spleen and formats it to
    [1, 3, 8, 224, 224] on the GTX 1650 Ti for zero-cost proxy calibration.
    """
    nii_files = sorted(glob.glob(os.path.join(data_dir, "**", "imagesTr", "*.nii.gz"), recursive=True))
    if not nii_files:
        raise FileNotFoundError(
            f"No NIfTI scans found under {data_dir}. Run Step 5 once or verify Task09_Spleen path."
        )

    sample_path = nii_files[0]
    print(f"Loading real calibration CT volume: {os.path.basename(sample_path)}")

    transforms = Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=(1.5, 1.5, 2.0), mode="bilinear"),
        ScaleIntensityRanged(keys=["image"], a_min=-57, a_max=164, b_min=0.0, b_max=1.0, clip=True),
        Resized(keys=["image"], spatial_size=(8, 224, 224), mode="trilinear"),
        EnsureTyped(keys=["image"])
    ])

    sample = transforms({"image": sample_path})["image"]  # [1, 8, 224, 224]
    scan_3d = sample.unsqueeze(0).repeat(1, 3, 1, 1, 1).to(device)  # [1, 3, 8, 224, 224]
    return scan_3d


# ==========================================
# Step 3 Verification on GTX 1650 Ti
# ==========================================
if __name__ == "__main__":
    print("=== STEP 3: GPU SynFlow Zero-Cost Proxy Evaluator (GTX 1650 Ti) ===")

    # 1. Bind to NVIDIA GeForce GTX 1650 Ti
    device = get_gpu_device()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # 2. Load BioCLIP & assemble Supernet on GPU
    bioclip_visual = load_and_inflate_bioclip_backbone()
    supernet = RealBioCLIP2MedSAM2Supernet(visual_backbone=bioclip_visual)
    evaluator = SynFlowEvaluator(supernet, device)

    # 3. Load real 3D Spleen CT scan tensor [1, 3, 8, 224, 224]
    real_3d_volume = load_real_calibration_scan(data_dir="./data/Task09_Spleen", device=device)

    # 4. Benchmark two candidate chromosomes on GTX 1650 Ti
    candidate_dense = {
        "adapter_mask": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "decoder_depth": 6
    }
    candidate_sparse = {
        "adapter_mask": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
        "decoder_depth": 3
    }

    # GPU warm-up pass
    _ = evaluator.compute_score(real_3d_volume, candidate_sparse["adapter_mask"], candidate_sparse["decoder_depth"])

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    score_dense = evaluator.compute_score(
        real_3d_volume, candidate_dense["adapter_mask"], candidate_dense["decoder_depth"]
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    score_sparse = evaluator.compute_score(
        real_3d_volume, candidate_sparse["adapter_mask"], candidate_sparse["decoder_depth"]
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    t2 = time.perf_counter()

    vram_used_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    print("\n--- SynFlow Zero-Cost Proxy Results (Real CT Geometry) ---")
    print(f"Dense Candidate  (12 Adapters, 6 Decoders): {score_dense:.4e} | Time: {(t1 - t0) * 1000:.2f} ms")
    print(f"Sparse Candidate ( 6 Adapters, 3 Decoders): {score_sparse:.4e} | Time: {(t2 - t1) * 1000:.2f} ms")
    print(f"Peak GTX 1650 Ti VRAM Used                : {vram_used_mb:.2f} MB / 4096.00 MB")
    print("\nSUCCESS: Step 3 completed on GPU!")