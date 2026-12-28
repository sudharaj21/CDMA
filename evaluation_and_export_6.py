import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Sequence

# MONAI Evaluation & Metric Imports
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    ScaleIntensityRanged, CropForegroundd, Activationsd, Invertd, AsDiscreted,
    KeepLargestConnectedComponentd
)
from monai.data import DataLoader as MonaiDataLoader, decollate_batch

# Import project modules from previous steps
from load_bioclip_1 import get_gpu_device, load_and_inflate_bioclip_backbone
from supernet_assembling_2 import RealBioCLIP2MedSAM2Supernet
from monai_datapipeline_5 import (
    ExtractedMedSAM2, get_decathlon_dataset, load_trained_model, load_nas_chromosome
)
from pipeline_config import (
    DATA_DIR, EXPORT_DIR, PIXDIM, HU_MIN, HU_MAX, ROI_SIZE, BEST_CKPT_PATH, EVAL_RESULTS_PATH
)


def get_eval_transforms() -> Compose:
    """
    Image is preprocessed exactly as in training; the label stays in its ORIGINAL
    space so metrics are computed on the clinical grid (predictions are inverted).
    """
    return Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=PIXDIM, mode="bilinear"),
        ScaleIntensityRanged(keys=["image"], a_min=HU_MIN, a_max=HU_MAX, b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys=["image"], source_key="image", allow_smaller=True),
    ])


def get_eval_dataloader(data_dir: str = DATA_DIR, transform: Compose = None):
    ds = get_decathlon_dataset(data_dir, "validation", transform or get_eval_transforms(), cache_rate=0.0)
    return MonaiDataLoader(ds, batch_size=1, shuffle=False, num_workers=0)


class ModelEvaluator:
    """
    Evaluates extracted 3D segmentation sub-networks on real CT scans using MONAI
    sliding-window inference and standard clinical metrics (DSC, HD95 in mm).
    """
    def __init__(self, device: torch.device, eval_transforms: Compose, keep_largest_cc: bool = True):
        self.device = device
        self.dice_metric = DiceMetric(include_background=True, reduction="mean")
        self.hd95_metric = HausdorffDistanceMetric(include_background=True, percentile=95, reduction="mean")
        post = [
            Activationsd(keys="pred", sigmoid=True),
            Invertd(
                keys="pred",
                transform=eval_transforms,
                orig_keys="image",
                nearest_interp=False,
                to_tensor=True
            ),
            AsDiscreted(keys="pred", threshold=0.5),
        ]
        if keep_largest_cc:
            post.append(KeepLargestConnectedComponentd(keys="pred", applied_labels=[1]))
        self.post_trans = Compose(post)

    @torch.no_grad()
    def evaluate_model(
        self,
        model: nn.Module,
        dataloader,
        roi_size: Sequence[int] = ROI_SIZE,
        overlap: float = 0.5,
        sw_batch_size: int = 2
    ) -> Dict[str, float]:
        model.eval()
        model.to(self.device)
        self.dice_metric.reset()
        self.hd95_metric.reset()
        use_amp = self.device.type == "cuda"

        latencies, per_case = [], []
        for batch_data in dataloader:
            images = batch_data["image"].to(self.device)

            if use_amp:
                torch.cuda.synchronize()
            start_time = time.perf_counter()
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                outputs = sliding_window_inference(
                    inputs=images,
                    roi_size=roi_size,
                    sw_batch_size=sw_batch_size,
                    predictor=model,
                    overlap=overlap,
                    mode="gaussian"
                )
            if use_amp:
                torch.cuda.synchronize()
            latencies.append(time.perf_counter() - start_time)

            batch_data["pred"] = outputs.float()
            for item in decollate_batch(batch_data):
                item = self.post_trans(item)
                pred = item["pred"].unsqueeze(0).cpu()
                label = (item["label"].unsqueeze(0) > 0.5).float().cpu()
                spacing = [float(s) for s in item["label"].pixdim]
                dice = self.dice_metric(y_pred=pred, y=label).item()
                hd95 = self.hd95_metric(y_pred=pred, y=label, spacing=spacing).item()
                name = os.path.basename(str(item["label"].meta.get("filename_or_obj", "case")))
                per_case.append((name, dice, hd95))
                print(f"  {name:<22} Dice {dice:.4f} | HD95 {hd95:7.2f} mm | {latencies[-1] * 1000:.0f} ms")

        dices = np.array([c[1] for c in per_case])
        hd95s = np.array([c[2] for c in per_case])
        return {
            "Dice_Score": float(dices.mean()),
            "Dice_Std": float(dices.std()),
            "HD95_mm": float(np.nanmean(hd95s)),
            "HD95_Std": float(np.nanstd(hd95s)),
            "Avg_Latency_ms": float(np.mean(latencies) * 1000.0),
            "Per_Case": per_case
        }


def compute_model_efficiency(model: nn.Module) -> Dict[str, float]:
    """Calculates parameter count and trainable percentage of the architecture."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "Total_Params_M": total_params / 1e6,
        "Trainable_Params_M": trainable_params / 1e6,
        "Frozen_Params_M": (total_params - trainable_params) / 1e6,
        "Trainable_Ratio_Pct": (trainable_params / max(1, total_params)) * 100.0
    }


def export_model_artifacts(model: nn.Module, save_dir: str = EXPORT_DIR, roi_size: Sequence[int] = ROI_SIZE):
    """Saves PyTorch weights and exports a TorchScript trace for deployment."""
    os.makedirs(save_dir, exist_ok=True)
    model_eval = model.cpu().eval()

    weight_path = os.path.join(save_dir, "bioclip_medsam2_nas_optimal.pt")
    torch.save(model_eval.state_dict(), weight_path)
    print(f"Saved PyTorch State Dict -> {weight_path}")

    try:
        dummy_input = torch.rand(1, 1, *roi_size)
        with torch.no_grad():
            traced_model = torch.jit.trace(model_eval, dummy_input, check_trace=False)
        script_path = os.path.join(save_dir, "bioclip_medsam2_nas_optimal.ptc")
        traced_model.save(script_path)
        print(f"Saved TorchScript Module (fixed input {tuple(dummy_input.shape)}) -> {script_path}")
    except Exception as e:
        print(f"TorchScript trace skipped: {e}")


# ==========================================
# Main Evaluation & Export Pipeline
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 6: evaluate the fine-tuned NAS model and export it")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--checkpoint", default=BEST_CKPT_PATH)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--no-export", action="store_true")
    args = parser.parse_args()

    print("=== STEP 6: Volumetric Evaluation, Baseline Benchmark & Export ===")
    device = get_gpu_device()

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"{args.checkpoint} not found - run Step 5 (fine-tuning) first.")

    # 1. Rebuild the NAS-discovered architecture and load the fine-tuned weights
    nas_model, ckpt = load_trained_model(args.checkpoint)
    roi_size = tuple(ckpt.get("roi_size", ROI_SIZE))
    nas_mask, nas_depth = nas_model.optimal_adapter_mask, nas_model.optimal_decoder_depth
    nas_mask_json, nas_depth_json = load_nas_chromosome()
    if (list(nas_mask_json), nas_depth_json) != (nas_mask, nas_depth):
        print("[Warning] Checkpoint architecture differs from nas_search_results.json; evaluating the checkpoint's architecture.")

    # 2. Dense baseline architecture (all 12 adapters, 6 decoder layers) for the efficiency comparison
    supernet = RealBioCLIP2MedSAM2Supernet(visual_backbone=nas_model.visual_backbone)
    dense_eff = compute_model_efficiency(ExtractedMedSAM2(supernet, [1] * 12, 6))
    del supernet
    nas_eff = compute_model_efficiency(nas_model)

    # 3. Held-out labelled cases (MSD test images have no public labels)
    eval_transforms = get_eval_transforms()
    test_dataloader = get_eval_dataloader(args.data_dir, eval_transforms)

    print("\nEvaluating NAS Optimal Model on held-out scans (original image space)...")
    evaluator = ModelEvaluator(device, eval_transforms)
    nas_results = evaluator.evaluate_model(nas_model, test_dataloader, roi_size=roi_size, overlap=args.overlap)

    lines = [
        "=" * 60,
        "MODEL EFFICIENCY & PARAMETER COMPARISON",
        "=" * 60,
        f"Dense Baseline  : {dense_eff['Total_Params_M']:.2f}M Total | {dense_eff['Trainable_Params_M']:.2f}M Trainable ({dense_eff['Trainable_Ratio_Pct']:.2f}%)",
        f"NAS Optimal     : {nas_eff['Total_Params_M']:.2f}M Total | {nas_eff['Trainable_Params_M']:.2f}M Trainable ({nas_eff['Trainable_Ratio_Pct']:.2f}%)",
        f"Parameter Savings: {((dense_eff['Trainable_Params_M'] - nas_eff['Trainable_Params_M']) / dense_eff['Trainable_Params_M']) * 100:.2f}% reduction in trainable weights",
        f"NAS Architecture : adapters {nas_mask} ({sum(nas_mask)}/12) | decoder depth {nas_depth}/6",
        f"Checkpoint       : {args.checkpoint} (epoch {ckpt.get('epoch')}, best val Dice during training {ckpt.get('best_val_dice', float('nan')):.4f})",
        "",
        "=" * 60,
        f"REAL SCAN EVALUATION RESULTS ({len(nas_results['Per_Case'])} held-out cases, original spacing, largest-CC post-processing)",
        "=" * 60,
        f"Mean Dice Score (DSC)  : {nas_results['Dice_Score']:.4f} +/- {nas_results['Dice_Std']:.4f}",
        f"95% Hausdorff Distance : {nas_results['HD95_mm']:.2f} +/- {nas_results['HD95_Std']:.2f} mm",
        f"Inference Latency/Scan : {nas_results['Avg_Latency_ms']:.2f} ms ({device.type}, sliding window {roi_size}, overlap {args.overlap})",
        "",
        "Per-case results:",
    ] + [f"  {n:<22} Dice {d:.4f} | HD95 {h:.2f} mm" for n, d, h in nas_results["Per_Case"]]

    os.makedirs(EXPORT_DIR, exist_ok=True)
    with open(EVAL_RESULTS_PATH, "w", encoding="utf-8") as results_file:
        results_file.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nEvaluation results saved to {EVAL_RESULTS_PATH}")

    # 4. Export Final Model Artifacts
    if not args.no_export:
        print("\nExporting Model Artifacts...")
        export_model_artifacts(nas_model, save_dir=EXPORT_DIR, roi_size=roi_size)

    print("\nSUCCESS: Step 6 completed! Full BioCLIP-to-MedSAM2 NAS methodology verified and exported.")
