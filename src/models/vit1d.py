# src/models/vit1d.py
"""
1D Vision Transformer for ECG Classification.
Includes Stochastic Depth and Global Average Pooling options.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any
from omegaconf import DictConfig, OmegaConf

from ..utils.logger import get_logger
from ..utils.config import get_config
from ..registry import register_model


# ---------------------- Helper: Drop Path ----------------------
def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample."""
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1) 
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""
    def __init__(self, drop_prob: float = None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


# ---------------------- 1D Patch Embedding ----------------------
class PatchEmbedding1d(nn.Module):
    """Convert 1D signal into patch embeddings using Conv1d."""
    def __init__(self, in_channels: int, patch_size: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Conv1d(
            in_channels, embed_dim, 
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L) -> (B, Embed, Patches) -> (B, Patches, Embed)
        x = self.proj(x)
        x = x.transpose(1, 2)
        return x


# ---------------------- Attention ----------------------
class Attention1d(nn.Module):
    """Multi-head Self Attention."""
    def __init__(self, embed_dim: int, num_heads: int = 8, attn_drop: float = 0., proj_drop: float = 0.):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        # (B, N, 3, Heads, HeadDim) -> (3, B, Heads, N, HeadDim)
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# ---------------------- Transformer Block ----------------------
class TransformerBlock1d(nn.Module):
    """ViT Encoder Block with DropPath support."""
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, 
                 attn_drop: float = 0., proj_drop: float = 0., drop_path: float = 0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = Attention1d(embed_dim, num_heads, attn_drop, proj_drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(proj_drop),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(proj_drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# ---------------------- Main Model ----------------------
@register_model("vit1d")
class ViT1d(nn.Module):
    def __init__(self, cfg: DictConfig | Dict[str, Any]):
        super().__init__()
        if not isinstance(cfg, DictConfig):
            cfg = OmegaConf.create(cfg)
        
        self.logger = get_logger()

        # Configs
        self.in_channels = get_config(cfg, "in_channels", 12, type_=int)
        self.signal_length = get_config(cfg, "signal_length", 5000, type_=int)
        self.patch_size = get_config(cfg, "patch_size", 50, type_=int)
        self.embed_dim = get_config(cfg, "embed_dim", 768, type_=int)
        self.num_heads = get_config(cfg, "num_heads", 12, type_=int)
        self.depth = get_config(cfg, "depth", 12, type_=int)
        self.mlp_ratio = float(get_config(cfg, "mlp_ratio", 4.0))
        self.drop_rate = float(get_config(cfg, "drop_rate", 0.0))
        self.attn_drop = float(get_config(cfg, "attn_drop", 0.0))
        self.drop_path_rate = float(get_config(cfg, "drop_path_rate", 0.1)) # Stochastic depth rate
        self.pool_mode = get_config(cfg, "pool", "cls", type_=str) # 'cls' or 'mean'

        # Output Classes
        num_classes = (
            get_config(cfg, "num_classes") or
            get_config(cfg, "task.num_classes") or
            get_config(cfg, "output_dim")
        )
        if num_classes is None:
            raise ValueError("num_classes is required.")
        self._num_classes = int(num_classes)

        # Validation
        if self.signal_length % self.patch_size != 0:
             raise ValueError(f"signal_length {self.signal_length} must be divisible by patch_size {self.patch_size}")
        self.num_patches = self.signal_length // self.patch_size

        self.logger.info(f"Building ViT1d: embed_dim={self.embed_dim}, depth={self.depth}, pool={self.pool_mode}")

        # Layers
        self.patch_embed = PatchEmbedding1d(self.in_channels, self.patch_size, self.embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, self.embed_dim))
        self.pos_drop = nn.Dropout(self.drop_rate)

        # Stochastic Depth Decay Rule
        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.depth)]

        self.blocks = nn.ModuleList([
            TransformerBlock1d(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
                attn_drop=self.attn_drop,
                proj_drop=self.drop_rate,
                drop_path=dpr[i]
            )
            for i in range(self.depth)
        ])

        self.norm = nn.LayerNorm(self.embed_dim)
        self.fc = nn.Linear(self.embed_dim, self._num_classes)

        # Init Weights
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]

        # 1. Patch Embedding
        x = self.patch_embed(x) # (B, N, D)

        # 2. Add CLS Token
        cls_token = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_token, x), dim=1) # (B, N+1, D)

        # 3. Add Positional Embedding
        x = x + self.pos_embed
        x = self.pos_drop(x)

        # 4. Transformer Blocks
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)

        # 5. Pooling & Classification
        if self.pool_mode == 'mean':
            x = x[:, 1:].mean(dim=1) # GAP (exclude CLS token)
        else:
            x = x[:, 0] # CLS token

        logits = self.fc(x)
        return logits
    
    @property
    def num_classes(self):
        return self._num_classes


# -------- Registry Helpers --------
def _with_config(cfg: Dict[str, Any], **kwargs) -> Dict[str, Any]:
    new_cfg = dict(cfg)
    new_cfg.update(kwargs)
    return new_cfg

def ViT1d_Small(cfg: Dict[str, Any]) -> nn.Module:
    return ViT1d(_with_config(cfg, embed_dim=384, num_heads=6, depth=12))

def ViT1d_Base(cfg: Dict[str, Any]) -> nn.Module:
    return ViT1d(_with_config(cfg, embed_dim=768, num_heads=12, depth=12))

def get_vit1d_model(variant: str = "base", **kwargs) -> nn.Module:
    cfg = kwargs
    table = {"small": ViT1d_Small, "base": ViT1d_Base}
    if variant not in table: raise ValueError(f"Unknown variant: {variant}")
    return table[variant](cfg)

__all__ = ["ViT1d", "get_vit1d_model"]