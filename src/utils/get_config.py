import inspect
import math
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List

import yaml

from torch import nn
from torch.nn.modules.loss import _Loss
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from .callbacks import BaseCallback
from ..configs import TrainConfig


def get_loss_from_config(loss_config: Dict, registry: Dict) -> _Loss:
    name = loss_config['name']
    kwargs = loss_config.get('kwargs', {})
    if name not in registry:
        raise ValueError(f"Loss function '{name}' not found in registry.")

    criterion = registry[name]
    sig = inspect.signature(criterion.__init__)
    valid_args = {k: v for k, v in kwargs.items() if k in sig.parameters and k != 'self'}

    return criterion(**valid_args)


def get_optim_from_config(
    optim_config: Dict,
    registry: Dict,
    model: nn.Module
) -> Optimizer:
    name = optim_config['name']
    kwargs = optim_config.get('kwargs', {})
    if name not in registry:
        raise ValueError(f"Optimizer '{name}' not found in registry.")

    optimizer = registry[name]
    sig = inspect.signature(optimizer.__init__)
    valid_args = {k: v for k, v in kwargs.items() if k in sig.parameters and k != 'self'}

    # Some optimizers (e.g. RAdam) expect tuple inputs for betas;
    # YAML stores them as lists.
    if ('betas' in valid_args and isinstance(valid_args['betas'], (list, tuple))):
        valid_args['betas'] = tuple(valid_args['betas'])

    multipliers = optim_config.get('paramwise_lr', {})
    if not multipliers:
        return optimizer(model.parameters(), **valid_args)

    if 'lr' not in valid_args or any(not isinstance(prefix, str) or not prefix for prefix in multipliers):
        raise ValueError("Parameter-group LR rules require nonempty prefixes and an explicit base LR.")
    if any(not math.isfinite(value) or value <= 0 for value in multipliers.values()):
        raise ValueError("Parameter-group LR multipliers must be finite and positive.")

    groups = {prefix: [] for prefix in multipliers}
    default = []
    for parameter_name, parameter in model.named_parameters():
        if parameter_name.startswith('module.'):
            parameter_name = parameter_name[len('module.'):]

        matching = [prefix for prefix in multipliers if parameter_name == prefix or parameter_name.startswith(prefix + '.')]
        if len(matching) > 1:
            raise ValueError("Parameter-group LR rules overlap.")

        (groups[matching[0]] if matching else default).append(parameter)

    if any(not parameters for parameters in groups.values()):
        raise ValueError("A parameter-group LR prefix matched no parameters.")

    parameters = [{'params': default, 'lr': valid_args['lr']}] if default else []
    parameters.extend([
        {'params': group, 'lr': valid_args['lr'] * multipliers[prefix]}
        for prefix, group in groups.items()
    ])
    return optimizer(parameters, **valid_args)


def get_optim_wrapper_from_config(
    optim_wrapper_config: Dict,
    registry: Dict,
    optimizer: Optimizer
) -> Optimizer:
    name = optim_wrapper_config['name']
    kwargs = optim_wrapper_config.get('kwargs', {})
    if name not in registry:
        raise ValueError(f"Optimizer wrapper '{name}' not found in registry.")

    optim_wrapper = registry[name]
    sig = inspect.signature(optim_wrapper.__init__)
    valid_args = {k: v for k, v in kwargs.items() if k in sig.parameters and k != 'self'}

    return optim_wrapper(optimizer, **valid_args)


def get_scheduler_from_config(scheduler_config: Dict, registry: Dict, optimizer: Optimizer) -> _LRScheduler:
    name = scheduler_config['name']
    kwargs = scheduler_config.get('kwargs', {})
    if name not in registry:
        raise ValueError(f"Scheduler '{name}' not found in registry.")

    scheduler = registry[name]
    sig = inspect.signature(scheduler.__init__)
    valid_args = {k: v for k, v in kwargs.items() if k in sig.parameters and k != 'self'}

    return scheduler(optimizer, **valid_args)


def get_callbacks_from_config(callbacks_config: List[Dict], registry: Dict) -> List[BaseCallback]:
    callbacks = []
    for cb_cfg in callbacks_config:
        name = cb_cfg['name']
        kwargs = cb_cfg.get('kwargs', {})
        if name not in registry:
            raise ValueError(f"Callback '{name}' not found in registry.")

        callback_cls = registry[name]
        sig = inspect.signature(callback_cls.__init__)
        valid_args = {k: v for k, v in kwargs.items() if k in sig.parameters and k != 'self'}
        callbacks.append(callback_cls(**valid_args))

    return callbacks


def load_yaml_config(path: str) -> Dict[str, Any]:
    """
    Load YAML and require model, data, and train configuration sections.

    Parameters
    ----------
    path : str
        Path to the YAML configuration file.

    Returns
    -------
    Dict[str, Any]
        Validated top-level configuration mapping.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file does not exist: {config_path}")

    with config_path.open('r', encoding='utf-8') as handle:
        payload = yaml.safe_load(handle)

    if not isinstance(payload, dict):
        raise ValueError("Top-level YAML content must be a mapping.")

    for required_key in ('model', 'data', 'train'):
        if required_key not in payload:
            raise ValueError(f"Missing '{required_key}' section in config: {config_path}")

    return payload


def build_train_config(train_config_dict: Dict[str, Any]) -> TrainConfig:
    """
    Build training configuration using recognized dataclass fields.

    Parameters
    ----------
    train_config_dict : Dict[str, Any]
        Training options; unrecognized keys are ignored.

    Returns
    -------
    TrainConfig
        Constructed object or collection described above.
    """
    valid_keys = {field.name for field in fields(TrainConfig)}
    filtered_config = {
        key: value
        for key, value in train_config_dict.items()
        if key in valid_keys
    }
    return TrainConfig.from_dict(filtered_config)
