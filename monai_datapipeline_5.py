import os
import csv
import json
import copy
import time
import math
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
from typing import List, Optional, Sequence, Tuple

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    ScaleIntensityRanged,
    CropForegroundd,
    SpatialPadd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    RandAffined,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandGaussianNoised,
    EnsureTyped
)
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
from monai.apps import DecathlonDataset
from monai.data import ThreadDataLoader, DataLoader as MonaiDataLoader

# Import GPU utility, BioCLIP inflator, and Supernet from Steps 1 & 2
from load_bioclip_1 import get_gpu_device, load_and_inflate_bioclip_backbone
from supernet_assembling_2 import RealBioCLIP2MedSAM2Supernet, _BioCLIPSegmentationBase
from pipeline_config import (
    DATA_DIR, PIXDIM, HU_MIN, HU_MAX, ROI_SIZE, NUM_SAMPLES,
    NAS_RESULTS_PATH, BEST_CKPT_PATH, LAST_CKPT_PATH, TRAIN_LOG_PATH,
    DEFAULT_ADAPTER_MASK, DEFAULT_DECODER_DEPTH
)


# ==========================================
# 1. Physically Pruned Extracted Sub-Network
# ==========================================
class ExtractedMedSAM2(_BioCLIPSegmentationBase):
    """
    Standalone segmentation model physically pruned according to the optimal
    chromosome (adapter_mask & decoder_depth) discovered by EA-NAS.
    Unused adapters and excess decoder layers are completely stripped to
    minimize GTX 1650 Ti VRAM footprint and inference latency.

    Input [B, 1, H, W, D] (MONAI layout, intensities in [0, 1]) -> logits [B, 1, H, W, D].
    """
    def __init__(
        self,
        supernet: RealBioCLIP2MedSAM2Supernet,
        optimal_adapter_mask: List[int],
        optimal_decoder_depth: int
    ):
        super().__init__()
        self.optimal_adapter_mask = [int(v) for v in optimal_adapter_mask]
        self.optimal_decoder_depth = int(optimal_decoder_depth)

        # Deep-copy backbone so supernet remains untouched for baseline comparisons
        self._init_common(copy.deepcopy(supernet.visual_backbone))
        self.freeze_backbone()

        # Retain ONLY active 3D adapters
        self.adapters = nn.ModuleDict({
            str(idx): copy.deepcopy(supernet.adapters[idx])
            for idx, active in enumerate(self.optimal_adapter_mask) if active == 1
        })
        self.detail_encoder = copy.deepcopy(supernet.detail_encoder)

        # Physically truncate decoder layers to optimal_decoder_depth
        self.decoder = copy.deepcopy(supernet.decoder)
        self.decoder.decoder_layers = nn.ModuleList(
            list(self.decoder.decoder_layers[:self.optimal_decoder_depth])
        )
        self.decoder.max_layers = self.optimal_decoder_depth

    def forward(self, x_3d: torch.Tensor) -> torch.Tensor:
        active = {int(k): m for k, m in self.adapters.items()}
        return self._forward_impl(x_3d, active, self.optimal_decoder_depth)


def trainable_state_dict(model: nn.Module) -> dict:
    """State dict without the frozen BioCLIP transformer (it is re-loaded from the hub)."""
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k not in frozen}


def load_nas_chromosome(path: str = NAS_RESULTS_PATH) -> Tuple[List[int], int]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            nas_info = json.load(f)
        print(f"Loaded NAS Chromosome from {path}:")
        return nas_info["optimal_adapter_mask"], nas_info["optimal_decoder_depth"]
    print("NAS JSON not found; using default sparse chromosome:")
    return list(DEFAULT_ADAPTER_MASK), DEFAULT_DECODER_DEPTH


def build_extracted_model(adapter_mask: List[int], decoder_depth: int, pretrained: bool = True) -> ExtractedMedSAM2:
    supernet = RealBioCLIP2MedSAM2Supernet(visual_backbone=load_and_inflate_bioclip_backbone(pretrained=pretrained))
    model = ExtractedMedSAM2(supernet, adapter_mask, decoder_depth)
    del supernet
    return model


def load_trained_model(ckpt_path: str = BEST_CKPT_PATH, pretrained: bool = True) -> Tuple[ExtractedMedSAM2, dict]:
    """Rebuilds the extracted architecture stored in a checkpoint and loads its trained weights."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_extracted_model(ckpt["optimal_adapter_mask"], ckpt["optimal_decoder_depth"], pretrained=pretrained)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    bad_missing = [k for k in missing if k not in frozen]
    if bad_missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch. Missing: {bad_missing[:5]} Unexpected: {unexpected[:5]}")
    print(f"Loaded trained weights from {ckpt_path} (epoch {ckpt.get('epoch')}, val Dice {ckpt.get('best_val_dice', float('nan')):.4f})")
    return model, ckpt


# ==========================================
# 2. Real MONAI 3D Train & Validation Loaders
# ==========================================
def get_base_transforms(keys=("image", "label"), track_meta: bool = False) -> list:
    """Deterministic preprocessing shared by training, validation and evaluation."""
    keys = list(keys)
    modes = ["bilinear" if k == "image" else "nearest" for k in keys]
    return [
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS"),
        Spacingd(keys=keys, pixdim=PIXDIM, mode=modes),
        ScaleIntensityRanged(keys=["image"], a_min=HU_MIN, a_max=HU_MAX, b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys=keys, source_key="image", allow_smaller=True),
        EnsureTyped(keys=keys, dtype=torch.float32, track_meta=track_meta),
    ]


def get_train_transforms(roi_size: Sequence[int] = ROI_SIZE, num_samples: int = NUM_SAMPLES) -> Compose:
    keys = ["image", "label"]
    return Compose(
        get_base_transforms(keys)
        + [
            SpatialPadd(keys=keys, spatial_size=roi_size),
            # ---- random part (re-run every epoch, cached part above runs once) ----
            RandCropByPosNegLabeld(
                keys=keys,
                label_key="label",
                spatial_size=roi_size,
                pos=2,
                neg=1,
                num_samples=num_samples,
                image_key="image",
                image_threshold=0
            ),
            RandAffined(
                keys=keys,
                prob=0.2,
                rotate_range=(0.0, 0.0, np.pi / 12),
                scale_range=(0.1, 0.1, 0.0),
                mode=("bilinear", "nearest"),
                padding_mode="zeros"
            ),
            RandFlipd(keys=keys, prob=0.2, spatial_axis=0),
            RandFlipd(keys=keys, prob=0.2, spatial_axis=1),
            RandFlipd(keys=keys, prob=0.2, spatial_axis=2),
            RandRotate90d(keys=keys, prob=0.2, max_k=3, spatial_axes=(0, 1)),
            RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.5),
            RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
            RandGaussianNoised(keys=["image"], prob=0.1, std=0.01),
        ]
    )


def get_val_transforms() -> Compose:
    return Compose(get_base_transforms(["image", "label"]))


def get_decathlon_dataset(data_dir: str, section: str, transform, cache_rate: float = 1.0, num_workers: int = 4):
    task_dir = os.path.join(data_dir, "Task09_Spleen")
    os.makedirs(data_dir, exist_ok=True)
    return DecathlonDataset(
        root_dir=data_dir,
        task="Task09_Spleen",
        section=section,
        transform=transform,
        download=not os.path.isdir(task_dir),  # avoid re-downloading/re-hashing the 1.5 GB archive
        cache_rate=cache_rate,
        num_workers=num_workers,
        seed=0,
        val_frac=0.2,
        progress=False
    )


def get_monai_3d_dataloaders(
    data_dir: str = DATA_DIR,
    batch_size: int = 1,
    roi_size: Sequence[int] = ROI_SIZE,
    num_samples: int = NUM_SAMPLES,
    cache_rate: float = 1.0,
    num_workers: int = 2
):
    """
    Cached training/validation loaders for Task09_Spleen at native 1.5x1.5x2.0 mm spacing.
    Training draws random (H, W, D) patches; validation returns full volumes for
    sliding-window inference (same geometry as training, no resizing).
    """
    print(f"Caching real 3D CT scans from '{data_dir}' into RAM...")
    train_ds = get_decathlon_dataset(data_dir, "training", get_train_transforms(roi_size, num_samples), cache_rate)
    val_ds = get_decathlon_dataset(data_dir, "validation", get_val_transforms(), cache_rate)
    print(f"Dataset Ready -> Training Volumes: {len(train_ds)} | Validation Volumes: {len(val_ds)}")

    # Thread workers share the RAM cache (no Windows process spawning / pickling of the cache)
    train_loader = ThreadDataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, use_thread_workers=num_workers > 0, pin_memory=torch.cuda.is_available()
    )
    val_loader = MonaiDataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)
    return train_loader, val_loader


# ==========================================
# 3. GTX 1650 Ti Mixed-Precision Fine-Tuning
# ==========================================
def _param_groups(model: nn.Module, lr: float, weight_decay: float, patch_embed_lr_scale: float = 0.1):
    groups = {"decay": [], "no_decay": [], "patch_embed": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("visual_backbone.conv1"):
            groups["patch_embed"].append(p)
        elif p.ndim <= 1 or "norm" in name:
            groups["no_decay"].append(p)
        else:
            groups["decay"].append(p)
    return [
        {"params": groups["decay"], "lr": lr, "weight_decay": weight_decay},
        {"params": groups["no_decay"], "lr": lr, "weight_decay": 0.0},
        # pre-trained patch embedding gets a smaller LR to preserve BioCLIP features
        {"params": groups["patch_embed"], "lr": lr * patch_embed_lr_scale, "weight_decay": weight_decay},
    ]


@torch.no_grad()
def validate(model, val_loader, device, roi_size, sw_batch_size: int = 2, overlap: float = 0.25) -> float:
    model.eval()
    dice_metric = DiceMetric(include_background=True, reduction="mean")
    use_amp = device.type == "cuda"
    for val_data in val_loader:
        v_img = val_data["image"].to(device, non_blocking=True)
        v_lbl = val_data["label"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            v_out = sliding_window_inference(
                v_img, roi_size, sw_batch_size, model, overlap=overlap, mode="gaussian"
            )
        dice_metric(y_pred=(v_out.float() > 0).float(), y=v_lbl)
    return dice_metric.aggregate().item()


def fine_tune_extracted_model(
    model: nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    epochs: int = 300,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    warmup_epochs: int = 10,
    grad_accum_steps: int = 1,
    val_interval: int = 10,
    roi_size: Sequence[int] = ROI_SIZE,
    save_path: str = BEST_CKPT_PATH,
    last_path: str = LAST_CKPT_PATH,
    log_path: str = TRAIN_LOG_PATH,
    resume: bool = False,
    max_steps_per_epoch: Optional[int] = None
) -> float:
    """
    Fine-tunes the extracted sub-network on real 3D CT patches using FP16 AMP,
    gradient checkpointing of the frozen ViT, warmup + cosine LR and gradient clipping.
    """
    model = model.to(device)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in trainable_params)

    print(f"\nTotal Parameters     : {total_params / 1e6:.2f}M")
    print(f"Trainable Parameters : {trainable_count / 1e6:.2f}M ({(trainable_count / total_params) * 100:.2f}%)")

    optimizer = torch.optim.AdamW(_param_groups(model, lr, weight_decay))
    steps_per_epoch = max(1, math.ceil(min(len(train_loader), max_steps_per_epoch or len(train_loader)) / grad_accum_steps))
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(warmup_epochs * steps_per_epoch, total_steps // 2)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loss_function = DiceCELoss(sigmoid=True, lambda_dice=1.0, lambda_ce=1.0, batch=True, smooth_nr=1e-5, smooth_dr=1e-5)

    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_dice, start_epoch = -1.0, 1
    if resume and os.path.exists(last_path):
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_state_dict"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        best_val_dice, start_epoch = state["best_val_dice"], state["epoch"] + 1
        print(f"Resumed from {last_path} at epoch {start_epoch} (best val Dice {best_val_dice:.4f})")

    if start_epoch == 1 or not os.path.exists(log_path):
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_dice", "lr", "epoch_sec", "peak_vram_mb"])

    print(f"\n--- Fine-Tuning on Real 3D CT Patches ({epochs} Epochs | ROI {tuple(roi_size)} | AMP={use_amp}) ---")
    train_start = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        running_loss, steps = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            torch.cuda.reset_peak_memory_stats(device)

        num_batches = min(len(train_loader), max_steps_per_epoch or len(train_loader))
        for step_idx, batch_data in enumerate(train_loader):
            if step_idx >= num_batches:
                break
            images = batch_data["image"].to(device, non_blocking=True)
            labels = batch_data["label"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
            loss = loss_function(logits.float(), labels) / grad_accum_steps
            scaler.scale(loss).backward()

            if (step_idx + 1) % grad_accum_steps == 0 or (step_idx + 1) == num_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            running_loss += loss.item() * grad_accum_steps
            steps += 1

        avg_train_loss = running_loss / max(1, steps)
        epoch_sec = time.perf_counter() - epoch_start
        peak_mb = torch.cuda.max_memory_allocated(device) / 1024 ** 2 if use_amp else 0.0
        cur_lr = optimizer.param_groups[0]["lr"]

        val_dice = float("nan")
        if epoch % val_interval == 0 or epoch == epochs:
            val_dice = validate(model, val_loader, device, roi_size)
            if val_dice > best_val_dice:
                best_val_dice = val_dice
                torch.save({
                    "model_state_dict": trainable_state_dict(model),
                    "optimal_adapter_mask": model.optimal_adapter_mask,
                    "optimal_decoder_depth": model.optimal_decoder_depth,
                    "roi_size": list(roi_size),
                    "best_val_dice": best_val_dice,
                    "epoch": epoch
                }, save_path)
                print(f"  --> Saved Best Model Checkpoint (Val Dice: {best_val_dice:.4f}) -> {save_path}")
            torch.save({
                "model_state_dict": trainable_state_dict(model),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "best_val_dice": best_val_dice,
                "epoch": epoch
            }, last_path)
            if use_amp:
                torch.cuda.empty_cache()

        elapsed_min = (time.perf_counter() - train_start) / 60.0
        print(
            f"Epoch [{epoch:03d}/{epochs:03d}] ({elapsed_min:.1f}m, {epoch_sec:.0f}s/ep) | "
            f"Loss: {avg_train_loss:.4f} | LR: {cur_lr:.2e} | Peak VRAM: {peak_mb:.0f} MB"
            + (f" | Val Dice: {val_dice:.4f} (best {best_val_dice:.4f})" if not math.isnan(val_dice) else "")
        )
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, f"{avg_train_loss:.5f}", f"{val_dice:.5f}", f"{cur_lr:.3e}", f"{epoch_sec:.1f}", f"{peak_mb:.0f}"])

    print(f"\nFine-Tuning Complete! Best Held-Out Validation Dice: {best_val_dice:.4f}")
    return best_val_dice


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==========================================
# Main Step 5 Execution on GTX 1650 Ti
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 5: extract NAS sub-network and fine-tune on Task09_Spleen")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--val-interval", type=int, default=10)
    parser.add_argument("--roi", type=int, nargs=3, default=list(ROI_SIZE), metavar=("H", "W", "D"),
                        help="training patch; H and W must be multiples of 16")
    parser.add_argument("--num-samples", type=int, default=NUM_SAMPLES, help="patches per volume per step")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cache-rate", type=float, default=1.0, help="fraction of volumes cached in RAM")
    parser.add_argument("--resume", action="store_true", help="resume from the last checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("=== STEP 5: Sub-Network Extraction & Real 3D CT Fine-Tuning (GTX 1650 Ti) ===")
    seed_everything(args.seed)
    device = get_gpu_device()

    # 1. Load optimal chromosome discovered in Step 4
    optimal_adapter_mask, optimal_decoder_depth = load_nas_chromosome()
    print(f"  Adapter Mask  : {optimal_adapter_mask} ({sum(optimal_adapter_mask)}/12 active)")
    print(f"  Decoder Depth : {optimal_decoder_depth}/6 layers")

    # 2. Build Supernet and physically prune to ExtractedMedSAM2
    extracted_model = build_extracted_model(optimal_adapter_mask, optimal_decoder_depth)

    # 3. Load cached real 3D Spleen CT training and validation splits
    train_loader, val_loader = get_monai_3d_dataloaders(
        data_dir=args.data_dir,
        batch_size=1,
        roi_size=tuple(args.roi),
        num_samples=args.num_samples,
        cache_rate=args.cache_rate,
        num_workers=args.workers
    )
    train_loader.dataset.transform.set_random_state(seed=args.seed)

    # 4. Fine-tune on GTX 1650 Ti
    fine_tune_extracted_model(
        model=extracted_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        grad_accum_steps=args.grad_accum,
        val_interval=args.val_interval,
        roi_size=tuple(args.roi),
        resume=args.resume
    )

    vram_used_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"Peak GTX 1650 Ti VRAM Used: {vram_used_mb:.2f} MB / 4096.00 MB")
    print("\nSUCCESS: Step 5 completed on GPU!")
