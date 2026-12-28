import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from typing import Dict, List, Sequence, Tuple

# Import Step 1 GPU utility and BioCLIP inflator
from load_bioclip_1 import get_gpu_device, load_and_inflate_bioclip_backbone, CLIP_MEAN, CLIP_STD

# 1-based ViT blocks whose hidden states feed the 1/2, 1/4 and 1/8 resolution skips
# (UNETR-style). The last block feeds the 1/16 bottleneck.
SKIP_BLOCKS = (3, 6, 9)
IN_PLANE_UP = (1, 2, 2)  # depth is never down/up-sampled (one ViT token grid per slice)


# ==========================================
# 0. Convolutional building blocks
# ==========================================
class ConvNormAct(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel_size=3, stride=1):
        padding = tuple(k // 2 for k in kernel_size) if isinstance(kernel_size, tuple) else kernel_size // 2
        super().__init__(
            nn.Conv3d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )


class ResBlock3D(nn.Module):
    """nnU-Net style residual block: (conv-IN-LReLU) x2 with a projected shortcut."""
    def __init__(self, in_ch: int, out_ch: int, stride=1):
        super().__init__()
        self.conv1 = ConvNormAct(in_ch, out_ch, 3, stride)
        self.conv2 = nn.Sequential(
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
        )
        self.skip = nn.Identity()
        if in_ch != out_ch or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.InstanceNorm3d(out_ch, affine=True),
            )
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class DetailEncoder3D(nn.Module):
    """
    Lightweight trainable CNN branch on the raw CT intensities. Supplies the
    high-resolution boundary detail that 16x16 ViT patches cannot represent.
    Outputs features at 1, 1/2, 1/4, 1/8 in-plane resolution (depth preserved).
    """
    def __init__(self, in_ch: int = 1, channels: Sequence[int] = (16, 32, 64, 128)):
        super().__init__()
        # Full resolution kept to a single conv to bound VRAM on 4 GB GPUs
        self.stem = ConvNormAct(in_ch, channels[0], 3)
        self.downs = nn.ModuleList([
            ResBlock3D(channels[i - 1], channels[i], stride=IN_PLANE_UP)
            for i in range(1, len(channels))
        ])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        feats = [self.stem(x)]
        for down in self.downs:
            feats.append(down(feats[-1]))
        return feats


# ==========================================
# 1. Lightweight 3D Spatial Bottleneck Adapter
# ==========================================
class Adapter3D(nn.Module):
    """
    Depthwise 3D spatial bottleneck adapter inserted after a ViT block. The ViT
    processes each CT slice as an independent 2D token sequence; the adapter
    re-assembles the slices into a 3D grid so its depthwise 3D convolution can
    exchange inter-slice (volumetric) context.
    """
    def __init__(self, in_dim: int = 768, bottleneck_dim: int = 64):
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

    def forward(self, x: torch.Tensor, token_shape: Tuple[int, int, int, int]) -> torch.Tensor:
        # x: [B*D, h*w, C] spatial tokens; token_shape = (B, D, h, w)
        B, D, h, w = token_shape
        res = self.act(self.down_proj(x))
        r = res.shape[-1]
        res = res.reshape(B, D, h, w, r).permute(0, 4, 1, 2, 3)
        res = res + self.conv3d(res)
        res = res.permute(0, 2, 3, 4, 1).reshape(B * D, h * w, r)
        return self.up_proj(self.act(res))


# ==========================================
# 2. Searchable Hybrid 3D Mask Decoder
# ==========================================
class ViTSkipProjection(nn.Module):
    """Projects ViT hidden states [B*D, h*w, E] to a 3D feature map upsampled in-plane."""
    def __init__(self, embed_dim: int, out_ch: int, num_up: int):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, out_ch)
        ups = []
        for _ in range(num_up):
            ups += [
                nn.ConvTranspose3d(out_ch, out_ch, IN_PLANE_UP, stride=IN_PLANE_UP, bias=False),
                nn.InstanceNorm3d(out_ch, affine=True),
                nn.LeakyReLU(0.01, inplace=True),
            ]
        self.ups = nn.Sequential(*ups)

    def forward(self, tokens: torch.Tensor, token_shape: Tuple[int, int, int, int]) -> torch.Tensor:
        B, D, h, w = token_shape
        x = self.proj(self.norm(tokens))
        x = x.reshape(B, D, h, w, -1).permute(0, 4, 1, 2, 3).contiguous()
        return self.ups(x)


class UpBlock3D(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, residual: bool = True):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, IN_PLANE_UP, stride=IN_PLANE_UP, bias=False)
        self.block = ResBlock3D(out_ch + skip_ch, out_ch) if residual else ConvNormAct(out_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skips: List[torch.Tensor]) -> torch.Tensor:
        x = self.up(x)
        return self.block(torch.cat([x] + skips, dim=1))


class BottleneckDecoderLayer(nn.Module):
    """
    Pre-norm transformer decoder layer (self-attention over all 3D tokens, cross-attention
    to the ViT output, MLP). Uses F.scaled_dot_product_attention so the memory-efficient
    kernel is used on the GPU instead of materialising N x N attention maps.
    """
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.nhead = nhead
        self.norm1 = nn.LayerNorm(d_model)
        self.self_qkv = nn.Linear(d_model, 3 * d_model)
        self.self_out = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm_mem = nn.LayerNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model)
        self.cross_kv = nn.Linear(d_model, 2 * d_model)
        self.cross_out = nn.Linear(d_model, d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def _attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        B, N, C = q.shape
        q, k, v = (t.reshape(B, -1, self.nhead, C // self.nhead).transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v)
        return out.transpose(1, 2).reshape(B, N, C)

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        q, k, v = self.self_qkv(self.norm1(x)).chunk(3, dim=-1)
        x = x + self.drop(self.self_out(self._attn(q, k, v)))
        k, v = self.cross_kv(self.norm_mem(memory)).chunk(2, dim=-1)
        x = x + self.drop(self.cross_out(self._attn(self.cross_q(self.norm2(x)), k, v)))
        return x + self.drop(self.mlp(self.norm3(x)))


class SearchableMaskDecoder(nn.Module):
    """
    Hybrid UNETR-style decoder.
      * Bottleneck (1/16): searchable stack of transformer decoder layers
        (self-attention over all 3D tokens + cross-attention to the ViT
        output) with a depthwise-conv 3D positional encoding.
      * Skip paths: ViT hidden states from blocks 3/6/9 and the CNN detail
        branch are fused at 1/8, 1/4, 1/2 and full in-plane resolution.
    Produces one-channel 3D mask logits at the input resolution.
    """
    grad_checkpointing: bool = True
    def __init__(
        self,
        embed_dim: int = 768,
        dec_dim: int = 256,
        max_layers: int = 6,
        cnn_channels: Sequence[int] = (16, 32, 64, 128),
    ):
        super().__init__()
        self.max_layers = max_layers
        self.in_norm = nn.LayerNorm(embed_dim)
        self.in_proj = nn.Linear(embed_dim, dec_dim)
        self.pos_conv = nn.Conv3d(dec_dim, dec_dim, 3, padding=1, groups=dec_dim)

        self.decoder_layers = nn.ModuleList([
            BottleneckDecoderLayer(
                d_model=dec_dim,
                nhead=8,
                dim_feedforward=4 * dec_dim,
                dropout=0.1
            )
            for _ in range(max_layers)
        ])
        self.out_norm = nn.LayerNorm(dec_dim)

        c0, c1, c2, c3 = cnn_channels
        # ViT skips: block 3 -> 1/2 (x8 up), block 6 -> 1/4 (x4), block 9 -> 1/8 (x2)
        self.skip_projs = nn.ModuleList([
            ViTSkipProjection(embed_dim, c1, num_up=3),
            ViTSkipProjection(embed_dim, c2, num_up=2),
            ViTSkipProjection(embed_dim, c3, num_up=1),
        ])
        self.up3 = UpBlock3D(dec_dim, c3 + c3, c3)
        self.up2 = UpBlock3D(c3, c2 + c2, c2)
        self.up1 = UpBlock3D(c2, c1 + c1, c1)
        self.up0 = UpBlock3D(c1, c0, c0, residual=False)
        self.head = nn.Conv3d(c0, 1, kernel_size=1)

    def forward(
        self,
        memory: torch.Tensor,
        skip_tokens: List[torch.Tensor],
        cnn_feats: List[torch.Tensor],
        active_layers: int,
        token_shape: Tuple[int, int, int, int],
    ) -> torch.Tensor:
        # memory: [B, D*h*w, E]
        B, D, h, w = token_shape
        mem = self.in_proj(self.in_norm(memory))
        dec_dim = mem.shape[-1]

        pos = self.pos_conv(mem.transpose(1, 2).reshape(B, dec_dim, D, h, w))
        x = mem + pos.flatten(2).transpose(1, 2)

        num_layers = min(active_layers, len(self.decoder_layers))
        for i in range(num_layers):
            if self.grad_checkpointing and torch.is_grad_enabled():
                x = checkpoint(self.decoder_layers[i], x, mem, use_reentrant=False)
            else:
                x = self.decoder_layers[i](x, mem)
        x = self.out_norm(x)
        x = x.transpose(1, 2).reshape(B, dec_dim, D, h, w)

        s1, s2, s3 = [proj(t, token_shape) for proj, t in zip(self.skip_projs, skip_tokens)]
        c0, c1, c2, c3 = cnn_feats

        x = self.up3(x, [c3, s3])
        x = self.up2(x, [c2, s2])
        x = self.up1(x, [c1, s1])
        x = self.up0(x, [c0])
        return self.head(x)


# ==========================================
# 3. Shared encoder/decoder forward logic
# ==========================================
class _BioCLIPSegmentationBase(nn.Module):
    """
    Input  : [B, 1 or 3, H, W, D] in MONAI's native (X, Y, Z) layout, intensities in [0, 1].
    Output : [B, 1, H, W, D] mask logits.
    H and W must be multiples of 16.
    """
    grad_checkpointing: bool = True

    def _init_common(self, visual_backbone: nn.Module):
        self.visual_backbone = visual_backbone
        self.embed_dim = self.visual_backbone.conv1.out_channels
        self.patch_size = self.visual_backbone.conv1.kernel_size[-1]
        self.num_blocks = len(self.visual_backbone.transformer.resblocks)
        self.register_buffer("clip_mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("clip_std", torch.tensor(CLIP_STD).view(1, 3, 1, 1, 1), persistent=False)

    def freeze_backbone(self):
        # Freeze pre-trained BioCLIP transformer weights; keep the inflated 3D patch projection trainable
        for param in self.visual_backbone.parameters():
            param.requires_grad = False
        for param in self.visual_backbone.conv1.parameters():
            param.requires_grad = True

    def _pos_embed(self, h: int, w: int, dtype: torch.dtype) -> torch.Tensor:
        pos = self.visual_backbone.positional_embedding
        cls_pos, grid_pos = pos[:1], pos[1:]
        g = math.isqrt(int(grid_pos.shape[0]))
        if (g, g) != (h, w):
            grid_pos = grid_pos.reshape(1, g, g, -1).permute(0, 3, 1, 2)
            grid_pos = F.interpolate(grid_pos.float(), size=(h, w), mode="bicubic", align_corners=False)
            grid_pos = grid_pos.permute(0, 2, 3, 1).reshape(h * w, -1)
        return torch.cat([cls_pos, grid_pos.to(cls_pos.dtype)], dim=0).to(dtype)

    def _run_block(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:
        # open_clip < 2.23 uses sequence-first nn.MultiheadAttention; newer versions are batch-first
        attn = getattr(block, "attn", None)
        batch_first = attn.batch_first if isinstance(attn, nn.MultiheadAttention) else True
        fn = block if batch_first else (lambda t: block(t.transpose(0, 1)).transpose(0, 1))
        if self.grad_checkpointing and torch.is_grad_enabled():
            return checkpoint(fn, x, use_reentrant=False)
        return fn(x)

    def _forward_impl(
        self,
        x: torch.Tensor,
        active_adapters: Dict[int, nn.Module],
        decoder_depth: int,
    ) -> torch.Tensor:
        if x.shape[1] not in (1, 3):
            raise ValueError(f"Expected 1 or 3 input channels, got {x.shape[1]}")
        # [B, C, H, W, D] -> [B, C, D, H, W]
        x = x.permute(0, 1, 4, 2, 3)
        B, _, D, H, W = x.shape
        if H % self.patch_size or W % self.patch_size:
            raise ValueError(f"In-plane size {(H, W)} must be a multiple of {self.patch_size}")

        gray = x.mean(dim=1, keepdim=True) if x.shape[1] == 3 else x
        vit_in = (gray.expand(-1, 3, -1, -1, -1) - self.clip_mean) / self.clip_std

        # 1. CNN detail branch on raw intensities
        cnn_feats = self.detail_encoder(gray)

        # 2. 3D patch embedding: [B, E, D, h, w] -> one 2D token sequence per slice
        feat = self.visual_backbone.conv1(vit_in)
        h, w = feat.shape[-2:]
        token_shape = (B, D, h, w)
        tokens = feat.permute(0, 2, 3, 4, 1).reshape(B * D, h * w, self.embed_dim)

        pos = self._pos_embed(h, w, tokens.dtype)
        cls = (self.visual_backbone.class_embedding.to(tokens.dtype) + pos[0]).expand(B * D, 1, -1)
        tokens = torch.cat([cls, tokens + pos[1:]], dim=1)
        tokens = self.visual_backbone.ln_pre(tokens)

        # 3. ViT blocks + active 3D adapters (applied to spatial tokens only)
        skip_tokens = []
        for idx, block in enumerate(self.visual_backbone.transformer.resblocks):
            tokens = self._run_block(block, tokens)
            adapter = active_adapters.get(idx)
            if adapter is not None:
                spatial = tokens[:, 1:]
                spatial = spatial + adapter(spatial, token_shape)
                tokens = torch.cat([tokens[:, :1], spatial], dim=1)
            if (idx + 1) in SKIP_BLOCKS:
                skip_tokens.append(tokens[:, 1:])

        memory = tokens[:, 1:].reshape(B, D * h * w, self.embed_dim)

        # 4. Hybrid decoder
        logits = self.decoder(memory, skip_tokens, cnn_feats, decoder_depth, token_shape)
        # [B, 1, D, H, W] -> [B, 1, H, W, D]
        return logits.permute(0, 1, 3, 4, 2)


# ==========================================
# 4. Complete BioCLIP-to-MedSAM2 Supernet
# ==========================================
class RealBioCLIP2MedSAM2Supernet(_BioCLIPSegmentationBase):
    """
    Wraps the inflated BioCLIP ViT-B/16 backbone with pre-trained positional
    embeddings, searchable 3D bottleneck adapters, a CNN detail branch and a
    searchable hybrid 3D decoder.
    """
    def __init__(self, visual_backbone: nn.Module, adapter_dim: int = 64, dec_dim: int = 256, max_decoder_layers: int = 6):
        super().__init__()
        self._init_common(visual_backbone)
        self.freeze_backbone()

        self.adapters = nn.ModuleList([
            Adapter3D(in_dim=self.embed_dim, bottleneck_dim=adapter_dim)
            for _ in range(self.num_blocks)
        ])
        self.detail_encoder = DetailEncoder3D(in_ch=1)
        self.decoder = SearchableMaskDecoder(
            embed_dim=self.embed_dim,
            dec_dim=dec_dim,
            max_layers=max_decoder_layers
        )

    def forward(
        self,
        x_3d: torch.Tensor,
        adapter_mask: List[int],
        decoder_depth: int
    ) -> torch.Tensor:
        active = {i: self.adapters[i] for i, on in enumerate(adapter_mask) if on}
        return self._forward_impl(x_3d, active, decoder_depth)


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

    # MONAI layout [B, C, H, W, D]
    sample_3d_input = torch.rand(1, 1, 160, 160, 32, device=device)
    sample_adapter_mask = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    sample_decoder_depth = 3

    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        output_mask_logits = supernet(
            x_3d=sample_3d_input,
            adapter_mask=sample_adapter_mask,
            decoder_depth=sample_decoder_depth
        )
    vram_used_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    print(f"\n3D Input Volume Shape   : {tuple(sample_3d_input.shape)}")
    print(f"Predicted Mask Logits   : {tuple(output_mask_logits.shape)}")
    print(f"Peak GTX 1650 Ti VRAM   : {vram_used_mb:.2f} MB / 4096.00 MB")
    print("\nSUCCESS: Step 2 completed on GPU!")
