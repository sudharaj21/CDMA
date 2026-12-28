import os
import json
import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict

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
    RandShiftIntensityd,
    Resized,
    EnsureTyped
)
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.apps import DecathlonDataset
from monai.data import DataLoader as MonaiDataLoader

# Import GPU utility, BioCLIP inflator, and Supernet from Steps 1 & 2
from load_bioclip_1 import get_gpu_device, load_and_inflate_bioclip_backbone
from supernet_assembling_2 import RealBioCLIP2MedSAM2Supernet


# ==========================================
# 1. Physically Pruned Extracted Sub-Network
# ==========================================
class ExtractedMedSAM2(nn.Module):
    """
    Standalone segmentation model physically pruned according to the optimal
    chromosome (adapter_mask & decoder_depth) discovered by EA-NAS.
    Unused adapters and excess decoder layers are completely stripped to
    minimize GTX 1650 Ti VRAM footprint and inference latency.
    """
    def __init__(
        self,
        supernet: RealBioCLIP2MedSAM2Supernet,
        optimal_adapter_mask: List[int],
        optimal_decoder_depth: int
    ):
        super().__init__()
        self.optimal_adapter_mask = optimal_adapter_mask
        self.optimal_decoder_depth = optimal_decoder_depth

        # Deep-copy backbone so supernet remains untouched for baseline comparisons
        self.visual_backbone = copy.deepcopy(supernet.visual_backbone)
        self.embed_dim = supernet.embed_dim

        # Retain ONLY active 3D adapters
        self.adapters = nn.ModuleDict()
        for idx, active in enumerate(optimal_adapter_mask):
            if active == 1:
                self.adapters[str(idx)] = copy.deepcopy(supernet.adapters[idx])

        # Physically truncate decoder layers to optimal_decoder_depth
        self.decoder = copy.deepcopy(supernet.decoder)
        self.decoder.decoder_layers = nn.ModuleList(
            list(self.decoder.decoder_layers[:optimal_decoder_depth])
        )
        self.decoder.max_layers = optimal_decoder_depth

    def forward(self, x_3d: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x_3d.shape

        # 1. 3D Patch Projection via inflated conv1
        x_feat = self.visual_backbone.conv1(x_3d)
        pD, pH, pW = x_feat.shape[2], x_feat.shape[3], x_feat.shape[4]
        patch_spatial_shape = (pD, pH, pW)

        # 2. Inject pre-trained 2D spatial positional embeddings across depth slices
        if hasattr(self.visual_backbone, "positional_embedding") and self.visual_backbone.positional_embedding is not None:
            pos_embed = self.visual_backbone.positional_embedding[1:, :]
            if pos_embed.shape[0] == pH * pW:
                pos_2d = pos_embed.transpose(0, 1).view(1, self.embed_dim, 1, pH, pW)
                x_feat = x_feat + pos_2d.to(dtype=x_feat.dtype, device=x_feat.device)

        # 3. Flatten spatial volume into token sequence
        x_tokens = x_feat.view(B, self.embed_dim, -1).transpose(1, 2).contiguous()

        if hasattr(self.visual_backbone, "class_embedding") and self.visual_backbone.class_embedding is not None:
            cls_token = self.visual_backbone.class_embedding.to(dtype=x_tokens.dtype, device=x_tokens.device)
            if hasattr(self.visual_backbone, "positional_embedding") and self.visual_backbone.positional_embedding is not None:
                cls_token = cls_token + self.visual_backbone.positional_embedding[:1, :].to(
                    dtype=x_tokens.dtype, device=x_tokens.device
                )
            x_tokens = torch.cat([cls_token.expand(B, 1, -1), x_tokens], dim=1)

        if hasattr(self.visual_backbone, "ln_pre"):
            x_tokens = self.visual_backbone.ln_pre(x_tokens)

        # 4. Sequential execution through ViT blocks + active 3D adapters
        num_spatial_tokens = pD * pH * pW
        for idx, block in enumerate(self.visual_backbone.transformer.resblocks):
            x_tokens = block(x_tokens)
            if self.optimal_adapter_mask[idx] == 1:
                if x_tokens.shape[1] > num_spatial_tokens:
                    cls_tok, spatial_toks = x_tokens[:, :1, :], x_tokens[:, 1:, :]
                    adapted_toks = spatial_toks + self.adapters[str(idx)](spatial_toks, patch_spatial_shape)
                    x_tokens = torch.cat([cls_tok, adapted_toks], dim=1)
                else:
                    x_tokens = x_tokens + self.adapters[str(idx)](x_tokens, patch_spatial_shape)

        spatial_tokens = x_tokens[:, 1:, :] if x_tokens.shape[1] > num_spatial_tokens else x_tokens

        # 5. Progressive 3D Mask Decoder
        return self.decoder(
            memory=spatial_tokens,
            active_layers=self.optimal_decoder_depth,
            patch_spatial_shape=patch_spatial_shape,
            target_spatial_shape=(D, H, W)
        )


# ==========================================
# 2. Real MONAI 3D Train & Validation Loaders
# ==========================================
def get_monai_3d_dataloaders(
    data_dir: str = "./data/Task09_Spleen",
    batch_size: int = 1,
    roi_size: Tuple[int, int, int] = (32, 160, 160)
):
    """
    Constructs cached training and validation DataLoaders for real 3D CT volumes
    from Medical Segmentation Decathlon (Task09_Spleen).
    """
    shared_transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys=["image"], a_min=-57, a_max=164, b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys=["image", "label"], source_key="image"),
    ]

    train_transforms = Compose(
        shared_transforms
        + [
            SpatialPadd(keys=["image", "label"], spatial_size=roi_size, mode=("constant", "constant")),
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=roi_size,
                pos=3,
                neg=1,
                num_samples=2,
                image_key="image"
            ),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
            Resized(keys=["image", "label"], spatial_size=(8, 224, 224), mode=("trilinear", "nearest")),
            EnsureTyped(keys=["image", "label"])
        ]
    )

    val_transforms = Compose(
        shared_transforms
        + [
            Resized(keys=["image", "label"], spatial_size=(8, 224, 224), mode=("trilinear", "nearest")),
            EnsureTyped(keys=["image", "label"])
        ]
    )

    os.makedirs(data_dir, exist_ok=True)
    print(f"Caching real 3D CT scans from '{data_dir}' into RAM...")

    train_ds = DecathlonDataset(
        root_dir=data_dir,
        task="Task09_Spleen",
        section="training",
        transform=train_transforms,
        download=True,
        cache_rate=1.0,
        num_workers=0
    )

    val_ds = DecathlonDataset(
        root_dir=data_dir,
        task="Task09_Spleen",
        section="validation",
        transform=val_transforms,
        download=True,
        cache_rate=1.0,
        num_workers=0
    )

    print(f"Dataset Ready -> Training Volumes: {len(train_ds)} | Validation Volumes: {len(val_ds)}")

    train_loader = MonaiDataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = MonaiDataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)
    return train_loader, val_loader


# ==========================================
# 3. GTX 1650 Ti Mixed-Precision Fine-Tuning
# ==========================================
def fine_tune_extracted_model(
    model: nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    epochs: int = 40,
    lr: float = 3e-4,
    grad_accum_steps: int = 4,
    save_path: str = "./exported_models/best_trained_nas_model.pt"
) -> float:
    """
    Fine-tunes the extracted sub-network on real 3D CT volumes using FP16
    Automatic Mixed Precision and gradient accumulation for 4 GB VRAM safety.
    """
    model = model.to(device)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in trainable_params)

    print(f"\nTotal Parameters     : {total_params / 1e6:.2f}M")
    print(f"Trainable Parameters : {trainable_count / 1e6:.2f}M ({(trainable_count / total_params) * 100:.2f}%)")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    loss_function = DiceCELoss(sigmoid=True, lambda_dice=1.0, lambda_ce=0.5)
    dice_metric = DiceMetric(include_background=False, reduction="mean")

    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_val_dice = -1.0
    train_start = time.perf_counter()

    print(f"\n--- Fine-Tuning on Real 3D CT Scans ({epochs} Epochs | Effective Batch = {grad_accum_steps}) ---")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch_data in enumerate(train_loader):
            images = batch_data["image"].to(device, non_blocking=True)
            labels = batch_data["label"].to(device, non_blocking=True)

            if images.shape[1] == 1:
                images = images.repeat(1, 3, 1, 1, 1)

            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(images)
                    loss = loss_function(logits, labels) / grad_accum_steps
                scaler.scale(loss).backward()

                if (step_idx + 1) % grad_accum_steps == 0 or (step_idx + 1) == len(train_loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            else:
                logits = model(images)
                loss = loss_function(logits, labels) / grad_accum_steps
                loss.backward()

                if (step_idx + 1) % grad_accum_steps == 0 or (step_idx + 1) == len(train_loader):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item() * grad_accum_steps
            steps += 1

        scheduler.step()
        avg_train_loss = running_loss / max(1, steps)

        # Evaluate on held-out validation set every 2 epochs
        if epoch % 2 == 0 or epoch == epochs:
            model.eval()
            dice_metric.reset()

            with torch.no_grad():
                for val_data in val_loader:
                    v_img = val_data["image"].to(device, non_blocking=True)
                    v_lbl = val_data["label"].to(device, non_blocking=True)
                    if v_img.shape[1] == 1:
                        v_img = v_img.repeat(1, 3, 1, 1, 1)

                    if use_amp:
                        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                            v_out = model(v_img)
                    else:
                        v_out = model(v_img)

                    v_pred = (torch.sigmoid(v_out) > 0.5).float()
                    dice_metric(y_pred=v_pred, y=v_lbl)

            val_dice = dice_metric.aggregate().item()
            elapsed_min = (time.perf_counter() - train_start) / 60.0
            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] ({elapsed_min:.1f}m) | "
                f"Train Loss: {avg_train_loss:.4f} | Val Dice: {val_dice:.4f}"
            )

            if val_dice > best_val_dice:
                best_val_dice = val_dice
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimal_adapter_mask": model.optimal_adapter_mask,
                    "optimal_decoder_depth": model.optimal_decoder_depth,
                    "best_val_dice": best_val_dice,
                    "epoch": epoch
                }, save_path)
                print(f"  --> Saved Best Model Checkpoint (Val Dice: {best_val_dice:.4f}) -> {save_path}")

            if use_amp:
                torch.cuda.empty_cache()

    print(f"\nFine-Tuning Complete! Best Held-Out Validation Dice: {best_val_dice:.4f}")
    return best_val_dice


# ==========================================
# Main Step 5 Execution on GTX 1650 Ti
# ==========================================
if __name__ == "__main__":
    print("=== STEP 5: Sub-Network Extraction & Real 3D CT Fine-Tuning (GTX 1650 Ti) ===")

    device = get_gpu_device()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # 1. Load optimal chromosome discovered in Step 4
    nas_json_path = "./exported_models/nas_search_results.json"
    if os.path.exists(nas_json_path):
        with open(nas_json_path, "r", encoding="utf-8") as f:
            nas_info = json.load(f)
        optimal_adapter_mask = nas_info["optimal_adapter_mask"]
        optimal_decoder_depth = nas_info["optimal_decoder_depth"]
        print(f"Loaded NAS Chromosome from {nas_json_path}:")
    else:
        optimal_adapter_mask = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
        optimal_decoder_depth = 3
        print("NAS JSON not found; using default sparse chromosome:")

    print(f"  Adapter Mask  : {optimal_adapter_mask} ({sum(optimal_adapter_mask)}/12 active)")
    print(f"  Decoder Depth : {optimal_decoder_depth}/6 layers")

    # 2. Build Supernet and physically prune to ExtractedMedSAM2
    bioclip_visual = load_and_inflate_bioclip_backbone()
    supernet = RealBioCLIP2MedSAM2Supernet(visual_backbone=bioclip_visual)
    extracted_model = ExtractedMedSAM2(
        supernet=supernet,
        optimal_adapter_mask=optimal_adapter_mask,
        optimal_decoder_depth=optimal_decoder_depth
    )

    # Free Supernet memory immediately after extraction
    del supernet
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Load cached real 3D Spleen CT training and validation splits
    train_loader, val_loader = get_monai_3d_dataloaders(
        data_dir="./data/Task09_Spleen",
        batch_size=1,
        roi_size=(32, 160, 160)
    )

    # 4. Fine-tune on GTX 1650 Ti
    fine_tune_extracted_model(
        model=extracted_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=40,
        lr=3e-4,
        grad_accum_steps=4,
        save_path="./exported_models/best_trained_nas_model.pt"
    )

    vram_used_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"Peak GTX 1650 Ti VRAM Used: {vram_used_mb:.2f} MB / 4096.00 MB")
    print("\nSUCCESS: Step 5 completed on GPU!")
    