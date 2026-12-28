import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

# Import Step 1 GPU utility and BioCLIP inflator
from load_bioclip_1 import get_gpu_device, load_and_inflate_bioclip_backbone


# ==========================================
# 1. Lightweight 3D Spatial Bottleneck Adapter
# ==========================================
class Adapter3D(nn.Module):
    """
    Depthwise-separable 3D spatial bottleneck adapter inserted in parallel
    with ViT transformer blocks to capture inter-slice volumetric context.
    """
    def __init__(self, in_dim: int = 768, bottleneck_dim: int = 48):
        super().__init__()
        self.down_proj = nn.Linear(in_dim, bottleneck_dim)
        self.act = nn.GELU()
        self.conv3d = nn.Conv3d(
            bottleneck_dim,
            bottleneck_dim,
            kernel_size=3,
            padding=1,
            groups=bottleneck_dim
        )
        self.up_proj = nn.Linear(bottleneck_dim, in_dim)

        # Zero-initialize up-projection so each adapter starts as an identity residual
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)

    def forward(self, x: torch.Tensor, spatial_shape: Tuple[int, int, int]) -> torch.Tensor:
        B, N, C = x.shape
        D, H, W = spatial_shape

        res = self.act(self.down_proj(x))
        res = res.transpose(1, 2).contiguous().view(B, -1, D, H, W)
        res = self.conv3d(res)
        res = res.view(B, -1, N).transpose(1, 2).contiguous()
        return self.up_proj(self.act(res))


# ==========================================
# 2. Searchable Progressive 3D Mask Decoder
# ==========================================
class SearchableMaskDecoder(nn.Module):
    """
    Dynamic segmentation decoder operating in a 256-dim latent space with
    progressive 3D transposed-convolution upsampling (14x14 -> 224x224)
    for sharp 3D organ boundaries and low GTX 1650 Ti VRAM usage.
    """
    def __init__(self, embed_dim: int = 768, dec_dim: int = 256, max_layers: int = 6):
        super().__init__()
        self.max_layers = max_layers
        self.in_proj = nn.Linear(embed_dim, dec_dim)

        self.decoder_layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=dec_dim,
                nhead=4,
                dim_feedforward=512,
                dropout=0.1,
                batch_first=True
            )
            for _ in range(max_layers)
        ])

        # Progressive 16x spatial upsampling: (pD, 14, 14) -> (pD, 224, 224)
        self.up_blocks = nn.Sequential(
            nn.ConvTranspose3d(dec_dim, 128, kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.InstanceNorm3d(128),
            nn.GELU(),
            nn.ConvTranspose3d(128, 64, kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.InstanceNorm3d(64),
            nn.GELU(),
            nn.ConvTranspose3d(64, 32, kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.InstanceNorm3d(32),
            nn.GELU(),
            nn.ConvTranspose3d(32, 16, kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.InstanceNorm3d(16),
            nn.GELU(),
            nn.Conv3d(16, 1, kernel_size=1)
        )

    def forward(
        self,
        memory: torch.Tensor,
        active_layers: int,
        patch_spatial_shape: Tuple[int, int, int],
        target_spatial_shape: Tuple[int, int, int]
    ) -> torch.Tensor:
        B, N, _ = memory.shape
        pD, pH, pW = patch_spatial_shape
        D, H, W = target_spatial_shape

        x = self.in_proj(memory)
        num_layers = min(active_layers, len(self.decoder_layers))
        for i in range(num_layers):
            x = self.decoder_layers[i](x, x)

        x_3d = x.transpose(1, 2).contiguous().view(B, -1, pD, pH, pW)
        logits = self.up_blocks(x_3d)

        if logits.shape[2:] != (D, H, W):
            logits = F.interpolate(logits, size=(D, H, W), mode="trilinear", align_corners=False)

        return logits


# ==========================================
# 3. Complete BioCLIP-to-MedSAM2 Supernet
# ==========================================
class RealBioCLIP2MedSAM2Supernet(nn.Module):
    """
    Wraps the inflated BioCLIP ViT-B/16 backbone with pre-trained positional
    embeddings, searchable 3D bottleneck adapters, and a searchable 3D decoder.
    """
    def __init__(self, visual_backbone: nn.Module):
        super().__init__()
        self.visual_backbone = visual_backbone

        # Freeze pre-trained BioCLIP transformer weights
        for param in self.visual_backbone.parameters():
            param.requires_grad = False

        # Unfreeze inflated 3D patch projection conv1
        for param in self.visual_backbone.conv1.parameters():
            param.requires_grad = True

        self.embed_dim = self.visual_backbone.conv1.out_channels
        self.num_blocks = len(self.visual_backbone.transformer.resblocks)

        self.adapters = nn.ModuleList([
            Adapter3D(in_dim=self.embed_dim, bottleneck_dim=48)
            for _ in range(self.num_blocks)
        ])

        self.decoder = SearchableMaskDecoder(
            embed_dim=self.embed_dim,
            dec_dim=256,
            max_layers=6
        )

    def forward(
        self,
        x_3d: torch.Tensor,
        adapter_mask: List[int],
        decoder_depth: int
    ) -> torch.Tensor:
        B, C, D, H, W = x_3d.shape

        # 1. 3D Patch Embedding: [B, 3, D, H, W] -> [B, 768, pD, pH, pW]
        x_feat = self.visual_backbone.conv1(x_3d)
        pD, pH, pW = x_feat.shape[2], x_feat.shape[3], x_feat.shape[4]
        patch_spatial_shape = (pD, pH, pW)

        # 2. Add BioCLIP's pre-trained 2D spatial positional embeddings across depth slices
        if hasattr(self.visual_backbone, "positional_embedding") and self.visual_backbone.positional_embedding is not None:
            pos_embed = self.visual_backbone.positional_embedding[1:, :]  # [196, 768]
            if pos_embed.shape[0] == pH * pW:
                pos_2d = pos_embed.transpose(0, 1).view(1, self.embed_dim, 1, pH, pW)
                x_feat = x_feat + pos_2d.to(dtype=x_feat.dtype, device=x_feat.device)

        # 3. Flatten spatial grid to token sequence: [B, pD*pH*pW, 768]
        x_tokens = x_feat.view(B, self.embed_dim, -1).transpose(1, 2).contiguous()

        # Prepend class token + class positional embedding
        if hasattr(self.visual_backbone, "class_embedding") and self.visual_backbone.class_embedding is not None:
            cls_token = self.visual_backbone.class_embedding.to(dtype=x_tokens.dtype, device=x_tokens.device)
            if hasattr(self.visual_backbone, "positional_embedding") and self.visual_backbone.positional_embedding is not None:
                cls_token = cls_token + self.visual_backbone.positional_embedding[:1, :].to(
                    dtype=x_tokens.dtype, device=x_tokens.device
                )
            x_tokens = torch.cat([cls_token.expand(B, 1, -1), x_tokens], dim=1)

        if hasattr(self.visual_backbone, "ln_pre"):
            x_tokens = self.visual_backbone.ln_pre(x_tokens)

        # 4. Forward through ViT blocks + active 3D adapters
        num_spatial_tokens = pD * pH * pW
        for idx, block in enumerate(self.visual_backbone.transformer.resblocks):
            x_tokens = block(x_tokens)

            if adapter_mask[idx] == 1:
                if x_tokens.shape[1] > num_spatial_tokens:
                    cls_tok, spatial_toks = x_tokens[:, :1, :], x_tokens[:, 1:, :]
                    adapted_toks = spatial_toks + self.adapters[idx](spatial_toks, patch_spatial_shape)
                    x_tokens = torch.cat([cls_tok, adapted_toks], dim=1)
                else:
                    x_tokens = x_tokens + self.adapters[idx](x_tokens, patch_spatial_shape)

        spatial_tokens = x_tokens[:, 1:, :] if x_tokens.shape[1] > num_spatial_tokens else x_tokens

        # 5. Progressive 3D Mask Decoder
        mask_logits = self.decoder(
            memory=spatial_tokens,
            active_layers=decoder_depth,
            patch_spatial_shape=patch_spatial_shape,
            target_spatial_shape=(D, H, W)
        )
        return mask_logits


# ==========================================
# Step 2 Verification on GTX 1650 Ti
# ==========================================
if __name__ == "__main__":
    print("=== STEP 2: Assembling Supernet on GTX 1650 Ti ===")

    device = get_gpu_device()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    bioclip_visual = load_and_inflate_bioclip_backbone()
    supernet = RealBioCLIP2MedSAM2Supernet(visual_backbone=bioclip_visual).to(device)
    supernet.eval()

    sample_3d_input = torch.randn(1, 3, 8, 224, 224, device=device)
    sample_adapter_mask = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    sample_decoder_depth = 3

    with torch.no_grad():
        if device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                output_mask_logits = supernet(
                    x_3d=sample_3d_input,
                    adapter_mask=sample_adapter_mask,
                    decoder_depth=sample_decoder_depth
                )
            vram_used_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        else:
            output_mask_logits = supernet(
                x_3d=sample_3d_input,
                adapter_mask=sample_adapter_mask,
                decoder_depth=sample_decoder_depth
            )
            vram_used_mb = 0.0

    print(f"\n3D Input Volume Shape   : {tuple(sample_3d_input.shape)}")
    print(f"Predicted Mask Logits   : {tuple(output_mask_logits.shape)}")
    print(f"Peak GTX 1650 Ti VRAM   : {vram_used_mb:.2f} MB / 4096.00 MB")
    print("\nSUCCESS: Step 2 completed on GPU!")