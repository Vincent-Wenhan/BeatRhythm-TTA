"""Evaluation strategy package."""

# Import strategies so that they register themselves with the global registry
from . import ecg_eval # noqa: F401
from .run_test import run_test

__all__ = [
    'ecg_eval',
    'run_test',
]
