# src/method/__init__.py
from .factory import build_adapter
from .base import Adapter

__all__ = ["build_adapter", "Adapter"]