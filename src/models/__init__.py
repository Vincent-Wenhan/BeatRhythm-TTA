"""Model package initialization and registration."""

from ..registry import register_model
from .resnet1d import ResNet1d
from .vit1d import ViT1d, ViT1d_Small, ViT1d_Base

# 1. ResNet1d Adapters
def ResNet18_1d(cfg): return ResNet1d({**cfg, "depth": "resnet18"})
def ResNet34_1d(cfg): return ResNet1d({**cfg, "depth": "resnet34"})
def ResNet50_1d(cfg): return ResNet1d({**cfg, "depth": "resnet50"})
def ResNet101_1d(cfg): return ResNet1d({**cfg, "depth": "resnet101"})
def ResNet152_1d(cfg): return ResNet1d({**cfg, "depth": "resnet152"})

# Register 1D ResNet
register_model('resnet1d')(ResNet1d) 
register_model('resnet18_1d')(ResNet18_1d)
register_model('resnet34_1d')(ResNet34_1d)
register_model('resnet50_1d')(ResNet50_1d)
register_model('resnet101_1d')(ResNet101_1d)
register_model('resnet152_1d')(ResNet152_1d)


# 2. ViT1d Adapters

# Register 1D ViT
register_model('vit1d')(ViT1d)
register_model('vit1d_small')(ViT1d_Small)
register_model('vit1d_base')(ViT1d_Base)
# register_model('vit1d_large')(ViT1d_Large) 

__all__ = [
    'ResNet1d', 
    'ResNet18_1d', 'ResNet34_1d', 'ResNet50_1d', 'ResNet101_1d', 'ResNet152_1d',
    'ViT1d', 'ViT1d_Small', 'ViT1d_Base',
]