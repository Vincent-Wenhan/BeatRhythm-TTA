"""
Core module initialization.
Exports trainer base classes, hooks, and experiment manager.
"""

# Import base trainer class and hook interface
from .trainer_base import TrainerBase, HookBase

# Import built-in hooks for timing, checkpointing, and learning rate scheduling
from .hooks import TimerHook, CheckpointHook, LearningRateSchedulerHook

# Import ECG-specific experiment manager
from .experiment_manager import ExperimentManager

__all__ = [
    'TrainerBase',
    'HookBase',
    'TimerHook',
    'CheckpointHook',
    'LearningRateSchedulerHook',
    'ExperimentManager',
]
