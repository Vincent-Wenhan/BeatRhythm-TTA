"""
Source code package initialization.
Exports version info, registry functions, core components, and utility functions.
"""

# Version information
__version__ = "1.0.0"
__author__ = "Unlearnable Examples Team"
__email__ = "example@example.com"

# Import registry functions for model/dataset/strategy registration and retrieval
from .registry import (
    register_model,
    register_dataset,
    register_dataset_builder,
    register_evaluation_strategy,
    get_model,
    get_dataset,
    get_dataset_builder,
    get_evaluation_strategy,
    list_models,
    list_datasets,
    list_dataset_builders,
    list_evaluation_strategies,
)

# Import core training components
from .core.trainer_base import TrainerBase
from .core.trainer_ecg import TrainerECG

# Import utility functions for logging, metrics, and random seed control
from .utils.logger import setup_logger
from .utils.metrics import AverageMeter, set_random_seed

__all__ = [
    # Version information
    '__version__', '__author__', '__email__',
    
    # Registry functions
    'register_model', 'register_dataset', 'register_dataset_builder', 'register_evaluation_strategy',
    'get_model', 'get_dataset', 'get_dataset_builder', 'get_evaluation_strategy',
    'list_models', 'list_datasets', 'list_dataset_builders', 'list_evaluation_strategies',
    
    # Core training components
    'TrainerBase', 'TrainerECG',
    
    # Utility functions
    'setup_logger', 'AverageMeter', 'set_random_seed',
]