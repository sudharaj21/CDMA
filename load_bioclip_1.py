import torch
import torch.nn as nn
import open_clip


def get_gpu_device() -> torch.device:
    """
    Configures and returns the NVIDIA GeForce GTX 1650 Ti (4 GB) CUDA device.
    Enables cuDNN benchmarking for optimal 3D convolution kernel selection.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(device)
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        print(f"[GPU Active] {gpu_name} ({vram_gb:.2f} GB VRAM)")
        return device
    else:
        print("[Warning] CUDA GPU not detected! Running on CPU.")
        print(" -> Run: pip install --upgrade --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124")
        return torch.device("cpu")


def load_and_inflate_bioclip_backbone(
    model_name: str = "hf-hub:imageomics/bioclip",
    depth_kernel: int = 3
) -> nn.Module:
    """
    1. Loads the real pre-trained BioCLIP (ViT-B/16) foundation model from Hugging Face.
    2. Inflates its 2D Patch Projection layer (conv1) into a 3D Volumetric Convolution
       layer using Central-Slice Initialization so pre-trained spatial filters are preserved.
    """
    print(f"Loading real pre-trained BioCLIP backbone ({model_name})...")
    
    # Load real BioCLIP vision-language model and extract the ViT-B/16 visual encoder
    clip_model, _, _ = open_clip.create_model_and_transforms(model_name)
    visual_backbone = clip_model.visual

    # Extract original 2D patch projection: Conv2d(3, 768, kernel_size=(16, 16), stride=(16, 16))
    conv2d_orig = visual_backbone.conv1
    in_channels = conv2d_orig.in_channels
    out_channels = conv2d_orig.out_channels
    kernel_size = conv2d_orig.kernel_size
    stride = conv2d_orig.stride

    # Construct 3D Volumetric Patch Projection: Conv3d(3, 768, kernel_size=(3, 16, 16), stride=(1, 16, 16))
    conv3d_inflated = nn.Conv3d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=(depth_kernel, kernel_size[0], kernel_size[1]),
        stride=(1, stride[0], stride[1]),
        padding=(depth_kernel // 2, 0, 0),
        bias=(conv2d_orig.bias is not None)
    )

    # Central-Slice Initialization: place 2D spatial weights at depth center, zero out neighbors
    with torch.no_grad():
        conv3d_inflated.weight.zero_()
        center_idx = depth_kernel // 2
        conv3d_inflated.weight[:, :, center_idx, :, :] = conv2d_orig.weight.clone()

        if conv2d_orig.bias is not None:
            conv3d_inflated.bias.copy_(conv2d_orig.bias)

    # Replace 2D patch embedding with inflated 3D patch embedding
    visual_backbone.conv1 = conv3d_inflated

    print(f"Central-slice weight inflation completed (3D Kernel: {conv3d_inflated.kernel_size}).")
    return visual_backbone


# ==========================================
# Step 1 Verification on GTX 1650 Ti
# ==========================================
if __name__ == "__main__":
    print("=== STEP 1: Real BioCLIP Loading & 3D Inflation (GTX 1650 Ti) ===")

    # 1. Bind to NVIDIA GeForce GTX 1650 Ti
    device = get_gpu_device()

    # 2. Load BioCLIP & Inflate to 3D, then move to GPU
    inflated_bioclip_backbone = load_and_inflate_bioclip_backbone().to(device)
    inflated_bioclip_backbone.eval()

    # 3. Verify 3D volumetric patch projection directly on GTX 1650 Ti with FP16 mixed precision
    sample_3d_scan = torch.randn(1, 3, 8, 224, 224, device=device)

    with torch.no_grad():
        if device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                patch_tokens_3d = inflated_bioclip_backbone.conv1(sample_3d_scan)
            vram_used_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        else:
            patch_tokens_3d = inflated_bioclip_backbone.conv1(sample_3d_scan)
            vram_used_mb = 0.0

    print(f"Input 3D Medical Scan Shape : {tuple(sample_3d_scan.shape)}")
    print(f"Output 3D Feature Map Shape : {tuple(patch_tokens_3d.shape)}")
    print(f"Peak GTX 1650 Ti VRAM Used  : {vram_used_mb:.2f} MB / 4096.00 MB")
    print("\nSUCCESS: Step 1 completed on GPU!")