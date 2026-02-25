# src/models/resnet1d.py
"""
1D ResNet for ECG Classification.
Adapted from standard torchvision ResNet with 1D convolutions.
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


# ---------------------- Basic Blocks ----------------------
class BasicBlock1d(nn.Module):
    """Standard ResNet Block (ResNet-18/34)."""
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, downsample: Optional[nn.Module] = None):
        super().__init__()
        # Conv1
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        # Conv2
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


class Bottleneck1d(nn.Module):
    """Bottleneck Block (ResNet-50/101/152)."""
    expansion = 4

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, downsample: Optional[nn.Module] = None):
        super().__init__()
        # 1x1 Conv
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        # 3x3 Conv
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        # 1x1 Conv (Expansion)
        self.conv3 = nn.Conv1d(out_channels, out_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(out_channels * self.expansion)
        
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


# ---------------------- Main Model ----------------------
@register_model("resnet1d")
class ResNet1d(nn.Module):
    def __init__(self, cfg: DictConfig | Dict[str, Any]):
        super().__init__()
        if not isinstance(cfg, DictConfig):
            cfg = OmegaConf.create(cfg)

        self.logger = get_logger()
        
        # --- Configs ---
        self.depth = get_config(cfg, "depth", "resnet18", type_=str)
        self.in_channels = get_config(cfg, "in_channels", 12, type_=int)
        self.drop_rate = float(get_config(cfg, "drop_rate", 0.0))
        self.dropout = nn.Dropout(p=self.drop_rate) if self.drop_rate > 0 else nn.Identity()
        
        # Stem Config (New: Flexibility for ECG)
        self.stem_kernel = get_config(cfg, "stem_kernel", 7, type_=int)
        self.stem_stride = get_config(cfg, "stem_stride", 2, type_=int)
        self.stem_pool = get_config(cfg, "stem_pool", True, type_=bool)

        # Output Classes
        num_classes = (
            get_config(cfg, "num_classes") or
            get_config(cfg, "model.num_classes") or
            get_config(cfg, "task.num_classes") or
            get_config(cfg, "output_dim")
        )
        if num_classes is None:
            raise ValueError("num_classes is required.")
        self._num_classes = int(num_classes)

        self.logger.info(
            f"Building ResNet1d: depth={self.depth}, num_classes={self._num_classes}, "
            f"stem=(k={self.stem_kernel},s={self.stem_stride},pool={self.stem_pool})"
        )

        # --- Layer Definitions ---
        layer_config = {
            "resnet18": (BasicBlock1d, [2, 2, 2, 2]),
            "resnet34": (BasicBlock1d, [3, 4, 6, 3]),
            "resnet50": (Bottleneck1d, [3, 4, 6, 3]),
            "resnet101": (Bottleneck1d, [3, 4, 23, 3]),
            "resnet152": (Bottleneck1d, [3, 8, 36, 3]),
        }

        if self.depth not in layer_config:
            raise ValueError(f"Unsupported depth: {self.depth}")

        block_class, num_blocks = layer_config[self.depth]

        # 1. Stem (Input Layer)
        # Padding is calculated to keep size same if stride=1, or reduced if stride>1
        padding = self.stem_kernel // 2
        self.conv1 = nn.Conv1d(
            self.in_channels, 64, 
            kernel_size=self.stem_kernel, stride=self.stem_stride, 
            padding=padding, bias=False
        )
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        
        if self.stem_pool:
            self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        else:
            self.maxpool = nn.Identity()
        self.inplanes = 64

        # 2. Residual Layers
        self.layer1 = self._make_layer(block_class, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block_class, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block_class, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block_class, 512, num_blocks[3], stride=2)

        # 3. Head
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self._num_ftrs = 512 * block_class.expansion
        self.rr_dim = int(get_config(cfg, "rr_dim", 0, type_=int))
        if self.rr_dim > 0:
            self.fc = nn.Linear(self._num_ftrs + self.rr_dim, self._num_classes)
        else:
            self.fc = nn.Linear(self._num_ftrs, self._num_classes)

        # Init Weights
        self.apply(self._init_weights)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes * block.expansion),
            )

        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv1d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, (nn.BatchNorm1d, nn.GroupNorm)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)
    
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return embedding features before classification head. Shape: (B, F)."""
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Layers
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Pool -> (B, F)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        x = self.dropout(x)
        
        return x
    
    def forward(self, x: torch.Tensor, rr_feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, C, L)
        feat = self.forward_features(x) # (B, F)

        # RR fusion is enabled
        if self.rr_dim > 0:
            if rr_feat is None:
                rr_feat = torch.zeros(feat.size(0), self.rr_dim, device=feat.device, dtype=feat.dtype)
            else:
                rr_feat = rr_feat.to(device=feat.device, dtype=feat.dtype)
                if rr_feat.dim() != 2 or rr_feat.size(1) != self.rr_dim:
                    raise ValueError(f"rr_feat shape must be (B, {self.rr_dim}), got {tuple(rr_feat.shape)}")
                
            feat = torch.cat([feat, rr_feat], dim=1) # (B, F + rr_dim)

        logits = self.fc(feat)
        return logits
    
    @property
    def num_classes(self):
        return self._num_classes


# -------- Registry Helpers --------
def get_resnet1d_model(depth: str = "resnet18", **kwargs):
    cfg = kwargs
    cfg['depth'] = depth
    return ResNet1d(cfg)

__all__ = ["ResNet1d", "get_resnet1d_model"]