"""
Experiment Manager
Responsible for coordinating different components during experiments.
"""

import os
import torch
import torch.nn as nn
from omegaconf import DictConfig, open_dict, OmegaConf, ListConfig

from hydra.core.hydra_config import HydraConfig

from ..core.hooks import CheckpointHook, MetricsLoggerHook
from ..utils.config import require_config, get_config
from ..utils.logger import get_logger
from ..utils.metrics import set_random_seed
from ..registry import get_dataset_builder, get_evaluation_strategy, get_model
from .trainer_ecg import TrainerECG

class ExperimentManager:
    """
    Experiment Manager for ECG classification + test-time adaptation.
    Handles data loading, model setup, and training loop orchestration.
    """

    def __init__(self, config: DictConfig):
        if not isinstance(config, DictConfig):
            raise TypeError(f"ExperimentManager expects DictConfig, got {type(config).__name__}")

        self.config = config
        self.logger = get_logger()

        # Device and seed
        self.device = self._resolve_device()
        self._set_seed()

        # Core components
        self.model = None
        self.criterion = None
        self.optimizer = None
        self.scheduler = None
        self.trainer = None

        # Data loaders
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None

        self.logger.info(f"[ECG] ExperimentManager initialized on device {self.device}")

    def _resolve_device(self) -> torch.device:
        gpu = int(get_config(self.config, "training.gpu", 0))
        if torch.cuda.is_available():
            return torch.device(f"cuda:{gpu}")
        return torch.device("cpu")

    def _set_seed(self) -> None:
        seed = get_config(self.config, "training.seed", 42)
        deterministic = get_config(self.config, "task.deterministic", "practical")
        set_random_seed(seed, mode=deterministic)
        self.logger.info(f"[ECG] Seed={seed} deterministic={deterministic}")

    def _build_dataset_builder(self, cfg_override=None):
        """
        Helper to instantiate a dataset builder.
        Allows passing a specific config (e.g., pointing to 'val.csv').
        """
        cfg = cfg_override if cfg_override is not None else self.config
        ds_cfg = require_config(cfg, "dataset")
        builder_name = ds_cfg.get("builder", "ecg")
        builder_cls = get_dataset_builder(builder_name)
        return builder_cls(cfg)

    def _ensure_model_ready(self):
        if self.model is None:
            raise ValueError("Call setup_model() before optimizer/scheduler/trainer")

    # --- Model ---
    def setup_model(self):
        """Instantiate model and move to device."""
        model_cfg = require_config(self.config, "model")
        name = require_config(model_cfg, "name")

        model_builder = get_model(name)
        self.model = model_builder(model_cfg).to(self.device)

        self.logger.info(f"[ECG] Model created: {name}")
        return self.model

    # --- Dataset ---
    def setup_data(self, mode="train"):
        """
        Build data loaders.
        Automatically switches label_csv to 'train.csv'/'val.csv'/'all.csv'
        based on the generated data structure if not explicitly set.
        """
        if mode == "train":
            # 1) Train Loader
            train_cfg = OmegaConf.create(OmegaConf.to_container(self.config, resolve=True))
            train_csv = get_config(train_cfg, "dataset.train_csv", "train.csv")

            with open_dict(train_cfg):
                train_cfg.dataset.train_csv = train_csv or "train.csv"

            self.logger.info(f"[Data] Loading Train set from: {train_cfg.dataset.train_csv}")
            train_builder = self._build_dataset_builder(train_cfg)
            train_ds = train_builder.get_dataset("train")
            self.train_loader = train_builder.get_loader("train", train_ds)

            # 2) Val Loader
            val_cfg = OmegaConf.create(OmegaConf.to_container(self.config, resolve=True))
            val_csv = get_config(val_cfg, "dataset.val_csv", "val.csv")

            with open_dict(val_cfg):
                val_cfg.dataset.val_csv = val_csv or "val.csv"

            self.logger.info(f"[Data] Loading Val set from: {val_cfg.dataset.val_csv}")
            val_builder = self._build_dataset_builder(val_cfg)
            val_ds = val_builder.get_dataset("val")
            self.val_loader = val_builder.get_loader("val", val_ds)

            return self.train_loader, self.val_loader

        elif mode == "test":
            # Test/TTA Loader
            test_cfg = OmegaConf.create(OmegaConf.to_container(self.config, resolve=True))
            target_csv = get_config(test_cfg, "dataset.test_csv", "all.csv")

            with open_dict(test_cfg):
                test_cfg.dataset.test_csv = target_csv or "all.csv"

            self.logger.info(f"[Data] Loading Test set from: {test_cfg.dataset.test_csv}")
            builder = self._build_dataset_builder(test_cfg)
            test_ds = builder.get_dataset("test")
            self.test_loader = builder.get_loader("test", test_ds)
            return self.test_loader

        else:
            raise ValueError(f"Unknown mode in setup_data: {mode}")

    # --- Loss ---
    def setup_criterion(self):
        """
        Setup loss function (safer & explicit):
        Use task.type to prevent accidentally treating multiclass as multilabel.

        task.type:
          - "multiclass": single-label K-way classification -> CrossEntropyLoss
          - "multilabel": multi-label K-way -> BCEWithLogitsLoss
          - "binary": binary classification -> BCEWithLogitsLoss (recommended num_classes=1)

        Optional weighting:
          - multiclass: training.class_weights (list[float] length K) -> CrossEntropyLoss(weight=...)
          - multilabel/binary: training.pos_weight (list[float] length K or 1) -> BCEWithLogitsLoss(pos_weight=...)
        """
        task_type = str(get_config(self.config, "task.type", "multiclass")).lower()
        num_classes = int(get_config(self.config, "model.num_classes", 1))

        # Optional weights
        class_weights = get_config(self.config, "training.class_weights", None)
        pos_weight = get_config(self.config, "training.pos_weight", None)

        if task_type == "multiclass":
            if num_classes < 2:
                raise ValueError(
                    f"[Loss] task.type=multiclass requires model.num_classes>=2, got {num_classes}"
                )

            weight_tensor = None
            if class_weights is not None:
                if not isinstance(class_weights, (list, tuple)) or len(class_weights) != num_classes:
                    raise ValueError(
                        f"[Loss] training.class_weights must be a list of length {num_classes}, got {class_weights}"
                    )

                class_weights = [float(x) for x in class_weights]
                weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=self.device)
            self.logger.info(
                f"[Loss] Using CrossEntropyLoss (classes={num_classes}, weighted={weight_tensor is not None})"
            )
            self.criterion = nn.CrossEntropyLoss(weight=weight_tensor)

        elif task_type in ("multilabel", "binary"):
            # For binary we strongly recommend num_classes=1; but allow >1 if user does multi-label-like binary heads.
            pw_tensor = None
            if pos_weight is not None:
                if isinstance(pos_weight, (int, float)):
                    pw_tensor = torch.tensor([float(pos_weight)], dtype=torch.float32, device=self.device)
                elif isinstance(pos_weight, (list, tuple)):
                    if task_type == "binary" and len(pos_weight) not in (1, num_classes):
                        raise ValueError(
                            f"[Loss] training.pos_weight length should be 1 or {num_classes}, got {len(pos_weight)}"
                        )
                    if task_type == "multilabel" and len(pos_weight) != num_classes:
                        raise ValueError(
                            f"[Loss] training.pos_weight must be a list of length {num_classes} for multilabel."
                        )
                    pw_tensor = torch.tensor(list(map(float, pos_weight)), dtype=torch.float32, device=self.device)
                else:
                    raise ValueError(f"[Loss] Unsupported training.pos_weight type: {type(pos_weight).__name__}")

            self.logger.info(
                f"[Loss] Using BCEWithLogitsLoss (classes={num_classes}, task_type={task_type}, pos_weight={pw_tensor is not None})"
            )
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=pw_tensor)

        else:
            raise ValueError(f"[Loss] Unknown task.type={task_type}. Use: multiclass | multilabel | binary")

        return self.criterion

    # --- Optimizer ---
    def setup_optimizer(self):
        self._ensure_model_ready()

        # Read optimizer type from config
        optimizer_type = str(get_config(self.config, "training.optimizer", "adam")).lower()
        
        # Get learning rate and weight decay from config
        lr = float(get_config(self.config, "training.lr", 1e-3))
        wd = float(get_config(self.config, "training.weight_decay", 1e-4))

        # Get optimizer-specific parameters from the config
        optimizer_config = get_config(self.config, f"training.optimizers.{optimizer_type}", {})
        
        # Default optimizer parameters
        default_params = {
            'adam': {'lr': lr, 'weight_decay': wd, 'betas': (0.9, 0.999), 'eps': 1e-8},
            'adamw': {'lr': lr, 'weight_decay': wd, 'betas': (0.9, 0.999), 'eps': 1e-8},
            'sgd': {'lr': lr, 'weight_decay': wd, 'momentum': 0.9}
        }
        
        # Get default params for the optimizer type
        params = default_params.get(optimizer_type, {'lr': lr, 'weight_decay': wd})
        
        # Override with any custom parameters from config
        for key, value in optimizer_config.items():
            if key in params or key in ['amsgrad', 'foreach', 'maximize', 'capturable', 'differentiable', 'fused', 'nesterov', 'dampening']:
                params[key] = value

        # Create optimizer based on type
        if optimizer_type == 'adam':
            self.optimizer = torch.optim.Adam(self.model.parameters(), **params)
            self.logger.info(f"[Optim] Adam created with lr={params['lr']}, wd={params['weight_decay']}")
        elif optimizer_type == 'adamw':
            self.optimizer = torch.optim.AdamW(self.model.parameters(), **params)
            self.logger.info(f"[Optim] AdamW created with lr={params['lr']}, wd={params['weight_decay']}")
        elif optimizer_type == 'sgd':
            self.optimizer = torch.optim.SGD(self.model.parameters(), **params)
            self.logger.info(f"[Optim] SGD created with lr={params['lr']}, wd={params['weight_decay']}")
        else:
            raise ValueError(f"Unsupported optimizer type: {optimizer_type}. Use: adam, adamw, or sgd")

        return self.optimizer

    # --- Scheduler ---
    def setup_scheduler(self):
        self._ensure_model_ready()
        if self.optimizer is None:
            raise ValueError("Call setup_optimizer() before setup_scheduler()")

        epochs = int(get_config(self.config, "training.epochs", 50))
        min_lr = float(get_config(self.config, "training.min_lr", 1e-6))

        # IMPORTANT: set eta_min to avoid LR -> 0 (which can stall late epochs)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=min_lr
        )
        self.logger.info(f"[Sched] CosineAnnealingLR created with T_max={epochs}, eta_min={min_lr}")
        return self.scheduler

    # --- Trainer ---
    def setup_trainer(self):
        self._ensure_model_ready()

        eval_name = require_config(self.config, "evaluation.strategy")
        eval_cls = get_evaluation_strategy(eval_name)
        eval_strategy = eval_cls(self.config)

        self.trainer = TrainerECG(self.config, self.device, eval_strategy)

        self.trainer.setup(
            model=self.model,
            criterion=self.criterion,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            evaluation_strategy=eval_strategy
        )

        # Register hooks
        # Handle case where Hydra might not be used (e.g. debugging)
        try:
            run_dir = HydraConfig.get().runtime.output_dir
        except Exception:
            run_dir = "outputs/debug"
            os.makedirs(run_dir, exist_ok=True)

        save_freq = int(get_config(self.config, "training.model_save_freq", 5))
        save_start = int(get_config(self.config, "training.model_save_start", 0))

        checkpoint_hook = CheckpointHook(
            save_dir=run_dir,
            save_freq=save_freq,
            save_start=save_start
        )
        metrics_hook = MetricsLoggerHook(log_every_n_epochs=1)

        self.trainer.register_hooks([checkpoint_hook, metrics_hook])

        return self.trainer

    # --- Execution ---
    def train(self, epochs: int | None = None):
        """
        Run training loop.
        """
        epochs = int(epochs if epochs is not None else get_config(self.config, "training.epochs", 50))

        if self.train_loader is None:
            raise ValueError("Train loader not initialized. Call setup_data('train') first.")

        return self.trainer.train(
            epochs=epochs,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            test_loader=self.test_loader
        )