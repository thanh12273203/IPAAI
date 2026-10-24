import math
from dataclasses import fields
from pathlib import Path
from typing import Any, Callable, Dict, List, TypeVar

import yaml

from torch import nn
from torch.nn.modules.loss import _Loss
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from .callbacks import BaseCallback
from ..configs import TrainConfig


_Component = TypeVar('_Component')


def _construct_component(
    constructor: Callable[..., _Component],
    kwargs: Dict,
    path: str,
    *args: object
) -> _Component:
    if not isinstance(kwargs, dict):
        raise ValueError(f"Configuration `{path}` must be a mapping.")

    # Let the owning constructor validate inherited parameters and forwarded kwargs.
    try:
        return constructor(*args, **kwargs)
    except TypeError as error:
        raise ValueError(f"Invalid configuration `{path}`: {error}") from error


def get_loss_from_config(loss_config: Dict, registry: Dict) -> _Loss:
    name = loss_config['name']
    kwargs = loss_config.get('kwargs', {})
    if name not in registry:
        raise ValueError(f"Loss function '{name}' not found in registry.")

    criterion = registry[name]
    return _construct_component(criterion, kwargs, f'loss.{name}.kwargs')


def get_optim_from_config(
    optim_config: Dict,
    registry: Dict,
    model: nn.Module
) -> Optimizer:
    name = optim_config['name']
    kwargs = optim_config.get('kwargs', {})
    if not isinstance(kwargs, dict):
        raise ValueError(f"Configuration `optimizer.{name}.kwargs` must be a mapping.")

    kwargs = kwargs.copy()
    if name not in registry:
        raise ValueError(f"Optimizer '{name}' not found in registry.")

    optimizer = registry[name]

    # Some optimizers (e.g. RAdam) expect tuple inputs for betas;
    # YAML stores them as lists.
    if 'betas' in kwargs and isinstance(kwargs['betas'], (list, tuple)):
        kwargs['betas'] = tuple(kwargs['betas'])

    multipliers = optim_config.get('paramwise_lr', {})
    if not multipliers:
        return _construct_component(optimizer, kwargs, f'optimizer.{name}.kwargs', model.parameters())

    if 'lr' not in kwargs or any(not isinstance(prefix, str) or not prefix for prefix in multipliers):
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

    parameters = [{'params': default, 'lr': kwargs['lr']}] if default else []
    parameters.extend([
        {'params': group, 'lr': kwargs['lr'] * multipliers[prefix]}
        for prefix, group in groups.items()
    ])
    return _construct_component(optimizer, kwargs, f'optimizer.{name}.kwargs', parameters)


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
    return _construct_component(optim_wrapper, kwargs, f'optimizer_wrapper.{name}.kwargs', optimizer)


def get_scheduler_from_config(scheduler_config: Dict, registry: Dict, optimizer: Optimizer) -> _LRScheduler:
    name = scheduler_config['name']
    kwargs = scheduler_config.get('kwargs', {})
    if name not in registry:
        raise ValueError(f"Scheduler '{name}' not found in registry.")

    scheduler = registry[name]
    return _construct_component(scheduler, kwargs, f'scheduler.{name}.kwargs', optimizer)


def get_callbacks_from_config(callbacks_config: List[Dict], registry: Dict) -> List[BaseCallback]:
    callbacks = []
    for index, cb_cfg in enumerate(callbacks_config):
        name = cb_cfg['name']
        kwargs = cb_cfg.get('kwargs', {})
        if name not in registry:
            raise ValueError(f"Callback '{name}' not found in registry.")

        callback_cls = registry[name]
        callbacks.append(_construct_component(callback_cls, kwargs, f'callbacks[{index}].{name}.kwargs'))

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
    Build training configuration and reject unrecognized dataclass fields.

    Parameters
    ----------
    train_config_dict : Dict[str, Any]
        Training options; unrecognized keys raise `ValueError`.

    Returns
    -------
    TrainConfig
        Constructed object or collection described above.
    """
    valid_keys = {field.name for field in fields(TrainConfig)}
    unknown = set(train_config_dict) - valid_keys
    if unknown:
        raise ValueError(f"Unknown configuration fields in `train`: {sorted(unknown)}.")

    return TrainConfig.from_dict(train_config_dict)
