import hashlib
import json
import math
from contextlib import nullcontext
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from typing import Callable, Dict, Iterator, Optional, Sequence, Tuple, Union, cast

from tqdm.auto import tqdm

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Sampler, Subset
from torch.utils.data.distributed import DistributedSampler

from .trainer import Trainer
from ..configs import FlowPureTrainConfig
from ..loss import flow_matching_loss, gaussian_flow_path
from ..models import FlowVelocityUNet
from ..utils.data import FlowPureDataset


class _ResumeSampler(Sampler[int]):
    def __init__(self, sampler: DistributedSampler) -> None:
        self.sampler = sampler
        self.offset = 0

    def __iter__(self) -> Iterator[int]:
        return islice(iter(self.sampler), self.offset, None)

    def __len__(self) -> int:
        return len(self.sampler) - self.offset


class _FlowMatchingLoss(nn.Module):
    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        return flow_matching_loss(prediction, target)


def _dataset_identity(dataset: Dataset) -> Dict:
    if isinstance(dataset, Subset):
        indices = list(dataset.indices)
        if (
            not indices or len(set(indices)) != len(indices)
            or any(index < 0 or index >= len(dataset.dataset) for index in indices)
        ):
            raise ValueError("FlowPure subsets must contain unique valid image indices.")

        return {'indices': indices, 'dataset': _dataset_identity(dataset.dataset)}
    if not isinstance(dataset, FlowPureDataset):
        raise TypeError("FlowPure training requires deterministic FlowPureDataset images or explicit subsets.")

    return dataset.identity


def _base_dataset(dataset: Dataset) -> FlowPureDataset:
    while isinstance(dataset, Subset):
        dataset = dataset.dataset

    if not isinstance(dataset, FlowPureDataset):
        raise TypeError("Expected FlowPureDataset.")

    return dataset


class FlowPureTrainer(Trainer):
    """
    Train paired Gaussian flow using shared optimizer, DDP and logging infrastructure.

    Parameters
    ----------
    model : FlowVelocityUNet
        FP32 velocity model; initialize its weights under the caller's seed.
    train_dataset : Dataset
        Training FlowPureDataset, optionally an explicit Subset for diagnostics.
    val_dataset : Dataset
        Development FlowPureDataset, optionally an explicit Subset.
    config : FlowPureTrainConfig, optional
        Optimizer, accumulation, local RNG, validation and checkpoint settings.
    device : str or torch.device, optional
        Per-process device. Initialize the process group externally for DDP.

    Notes
    -----
    Every camera image is a training item. Gaussian noise/time are generated
    online from `(seed, epoch, image_id)`; validation uses a separate seed and
    fixed epoch zero. Pair draws do not depend on batching, worker prefetch or
    rank. No global RNG is used for pairs or loader permutations. Distributed
    sampling includes its usual deterministic padding when images do not divide
    evenly across ranks; that count is recorded in run metadata.
    Gradients are divided by the actual global image count at each update, so
    unequal micro-batches and partial final windows remain correctly weighted.
    Checkpoints are permitted only at completed updates and preserve rank RNG,
    deterministic sampler position, epoch totals, optimizer and scheduler state.
    Training returns current weights; best weights remain a separate artifact.
    """

    def __init__(
        self,
        model: FlowVelocityUNet,
        train_dataset: Dataset,
        val_dataset: Dataset,
        config: Optional[FlowPureTrainConfig] = None,
        device: Optional[Union[str, torch.device]] = None
    ) -> None:
        self.train_config = config or FlowPureTrainConfig()
        self.train_config.__post_init__()
        train_identity, val_identity = _dataset_identity(train_dataset), _dataset_identity(val_dataset)
        train_base, val_base = _base_dataset(train_dataset), _base_dataset(val_dataset)
        if train_base.split != 'train' or val_base.split != 'development':
            raise ValueError("Train on official training scenes and validate on development scenes only.")
        if train_base.identity['manifest_sha256'] != val_base.identity['manifest_sha256']:
            raise ValueError("Training and development must use the same held-out scene manifest.")
        if train_base.transform.output_size != val_base.transform.output_size:
            raise ValueError("Training and validation image sizes must match.")
        if (
            not isinstance(model, FlowVelocityUNet)
            or any(parameter.dtype != torch.float32 for parameter in model.parameters())
        ):
            raise ValueError("FlowPure requires an FP32 FlowVelocityUNet.")

        super().__init__(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            config=self.train_config,
            device=None if device is None else torch.device(device)
        )
        self.optimizer_step = 0
        self.micro_step = 0
        self._epoch = 0
        self._batch_offset = 0
        self._window_images = 0
        self._epoch_state = self._init_epoch_state()
        self._train_sampler = cast(_ResumeSampler, self.train_loader.sampler)
        self._batches_per_epoch = math.ceil(len(self._train_sampler.sampler) / self.batch_size)
        self._contract = {
            'format': 'flowpure_training_v1',
            'model': repr(self.model_module),
            'train': asdict(self.train_config),
            'train_dataset': train_identity,
            'val_dataset': val_identity,
            'world_size': self.world_size,
            'device_type': self.device.type,
            'torch_version': str(torch.__version__),
            'cuda_version': torch.version.cuda,
            'precision': 'fp32',
            'pair_rng': 'sha256_seed_epoch_image_id_device_generator_v1',
            'effective_batch_size': self.batch_size * self.world_size * self.train_config.gradient_accumulation_steps,
            'sampler_padding_per_epoch': len(self._train_sampler.sampler) * self.world_size - len(train_dataset),
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_tf32': torch.backends.cudnn.allow_tf32
        }

    def _get_next_run_index(self) -> str:
        names = [super()._get_next_run_index() if self.rank == 0 else None]
        if self._is_distributed:
            dist.broadcast_object_list(names, src=0)

        return cast(str, names[0])

    def _build_criterion(self, config: Dict) -> nn.Module:
        return _FlowMatchingLoss()

    def _build_sampler(self, dataset: Optional[Dataset], shuffle: bool) -> Optional[Sampler[int]]:
        if dataset is None or not shuffle:
            return super()._build_sampler(dataset, shuffle)

        return _ResumeSampler(DistributedSampler(
            dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=True,
            seed=self.train_config.seed,
            drop_last=False
        ))

    def _build_dataloader(self, dataset: Dataset, sampler: Optional[Sampler[int]], shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            multiprocessing_context='spawn' if self.num_workers else None,
            persistent_workers=self.num_workers > 0,
            generator=torch.Generator().manual_seed(self.train_config.seed)
        )

    def _pair(
        self,
        images: Tensor,
        image_ids: Sequence[str],
        validation: bool = False
    ) -> Tuple[Tensor, Tensor, Tensor]:
        seed = self.train_config.validation_seed if validation else self.train_config.seed
        epoch = 0 if validation else self._epoch
        noises, times = [], []
        for image, image_id in zip(images, image_ids):
            key = json.dumps([seed, epoch, image_id]).encode()
            image_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'little') % (2 ** 63)
            generator = torch.Generator(device=self.device).manual_seed(image_seed)
            times.append(torch.rand((), generator=generator, device=self.device, dtype=torch.float32))
            noises.append(torch.randn(image.shape, generator=generator, device=self.device, dtype=torch.float32))

        time = torch.stack(times)
        state, target = gaussian_flow_path(images, time, torch.stack(noises), self.train_config.sigma_max)
        return time, state, target

    def _on_rank_zero(self, action: Callable[[], None]) -> None:
        error = [None]
        if self.rank == 0:
            try:
                action()
            except Exception as exception:
                error[0] = f"{type(exception).__name__}: {exception}"

        if self._is_distributed:
            dist.broadcast_object_list(error, src=0)

        if error[0] is not None:
            raise RuntimeError(f"Rank-zero output failed: {error[0]}")

    def write_run_metadata(self) -> None:
        """
        Persist resolved settings and source population before writing run artifacts.
        """
        def write() -> None:
            directory = Path(self.log_dir) / self.run_name
            directory.mkdir(parents=True, exist_ok=True)
            (directory / 'config.json').write_text(json.dumps(self._contract, indent=2) + '\n', encoding='utf-8')

        self._on_rank_zero(write)

    @torch.no_grad()
    def _run_validation_loop(self) -> Dict[str, float]:
        training = self.model.training
        self.model.eval()
        totals = self._init_epoch_state()
        try:
            model = self._evaluation_model()
            for images, image_ids in self.val_loader:
                images = images.to(self.device, non_blocking=self.pin_memory)
                time, state, target = self._pair(images, image_ids, validation=True)
                loss = self.criterion(model(time, state), target)
                self._update_epoch_state(totals, len(images), loss, 0.)

            return self._reduce_epoch_state(totals)
        finally:
            self.model.train(training)

    def evaluate(self) -> Dict[str, float]:
        """
        Measure fixed-noise development loss, with all DDP ranks participating.

        Returns
        -------
        Dict[str, float]
            Image-weighted `loss` and unused generic `metric` equal to zero.
        """
        return self._run_validation_loop()

    def _finish_epoch(self) -> None:
        train_metrics = self._reduce_epoch_state(self._epoch_state)
        val_metrics = self.evaluate()
        self._step_scheduler('epoch')
        self._step_scheduler('validation', val_metrics)
        self._update_history(self._epoch + 1, self.optimizer_step, train_metrics, val_metrics)
        score = val_metrics['loss']
        if self._is_better_best_model_score(score):
            self.best_model_score = score
            if self.best_model_path:
                self._on_rank_zero(lambda: self._atomic_save(self.model_module.state_dict(), self.best_model_path))

        self._on_rank_zero(lambda: self.log_csv({
            'epoch': self._epoch + 1,
            'step': self.optimizer_step,
            'train_loss': train_metrics['loss'],
            'val_loss': score,
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }))
        if self.rank == 0:
            tqdm.write(f"Epoch {self._epoch + 1}: train CFM {train_metrics['loss']:.6f}, development CFM {score:.6f}")

        self._epoch += 1
        self._batch_offset = 0
        self._epoch_state = self._init_epoch_state()

    def _backward_images(self, images: Tensor, image_ids: Sequence[str], boundary: bool) -> Tensor:
        time, state, target = self._pair(images, image_ids)
        context = self.model.no_sync() if self._is_distributed and not boundary else nullcontext()
        with context:
            loss = self.criterion(self.model(time, state), target)
            (loss * len(images)).backward()

        self._window_images += len(images)
        return loss.detach()

    def _apply_update(self) -> None:
        count = torch.tensor(float(self._window_images), device=self.device)
        if self._is_distributed:
            dist.all_reduce(count)

        for parameter in self.model.parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError("FlowPure requires finite gradients for every parameter.")

            parameter.grad.mul_(self.world_size / count)

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._window_images = 0
        self.optimizer_step += 1
        self._step_scheduler('optimizer_step')

    def train(self) -> Tuple[Dict, nn.Module]:
        """
        Run FP32 updates and save best/latest artifacts without restoring best weights.

        Returns
        -------
        Tuple[Dict, nn.Module]
            Validation history and the coherent current training model.
        """
        self._check_resumable_state()
        self.write_run_metadata()
        with self._interrupt_guard():
            while self._epoch < self.num_epochs and not self._limit_reached():
                sampler = self._train_sampler
                sampler.sampler.set_epoch(self._epoch)
                sampler.offset = self._batch_offset * self.batch_size
                self.train_loader.generator.manual_seed(self.train_config.seed + self._epoch)
                self.model.train()
                self.optimizer.zero_grad(set_to_none=True)
                batches = tqdm(self.train_loader, disable=not self.progress_bar or self.rank != 0)
                for batch_index, (images, image_ids) in enumerate(batches, start=self._batch_offset):
                    images = images.to(self.device, non_blocking=self.pin_memory)
                    at_end = batch_index + 1 == self._batches_per_epoch
                    boundary = (batch_index + 1) % self.train_config.gradient_accumulation_steps == 0 or at_end
                    loss = self._backward_images(images, image_ids, boundary)
                    self._update_epoch_state(self._epoch_state, len(images), loss, 0.)
                    self.micro_step += 1
                    self._batch_offset = batch_index + 1
                    if not boundary:
                        continue

                    self._apply_update()
                    if self.optimizer_step % self.logging_steps == 0:
                        metrics = self._reduce_epoch_state(self._epoch_state)
                        if self.rank == 0:
                            tqdm.write(f"Update {self.optimizer_step}: epoch CFM {metrics['loss']:.6f}")

                    if at_end:
                        self._finish_epoch()

                    stop = self._stop_at_boundary() or self._limit_reached()
                    cadence = self.train_config.checkpoint_steps
                    if at_end or stop or (cadence and self.optimizer_step % cadence == 0):
                        self.save_checkpoint()

                    if stop:
                        return self.history, self.model_module

        return self.history, self.model_module

    def _limit_reached(self) -> bool:
        limit = self.train_config.max_optimizer_steps
        return limit is not None and self.optimizer_step >= limit

    def _atomic_save(self, payload: Dict, destination: str) -> None:
        path = Path(destination)
        temporary = path.with_suffix('.tmp')
        try:
            torch.save(payload, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def save_checkpoint(
        self,
        epoch: Optional[int] = None,
        global_step: Optional[int] = None,
        epoch_progress: Optional[float] = None,
        epoch_state: Optional[Dict] = None
    ) -> None:
        """
        Replace the latest checkpoint at an update boundary; call on every rank.

        Parameters
        ----------
        epoch : int, optional
            Compatibility argument, must match the internal next-epoch index.
        global_step : int, optional
            Must match completed optimizer updates when supplied.
        epoch_progress : float, optional
            Must match the current fractional epoch when supplied.
        epoch_state : Dict, optional
            Must match the local image-weighted epoch totals when supplied.
        """
        self._check_resumable_state()
        for supplied, expected in (
            (epoch, self._epoch),
            (global_step, self.optimizer_step),
            (epoch_progress, self._epoch + self._batch_offset / self._batches_per_epoch),
            (epoch_state, self._epoch_state)
        ):
            if supplied is not None and supplied != expected:
                raise ValueError("Checkpoint arguments differ from the internal training state.")

        if self._window_images:
            raise RuntimeError("Checkpointing requires a completed accumulation window.")
        if self.checkpoint_path is None:
            return

        local = {
            'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None,
            'epoch_state': self._epoch_state
        }
        ranks = [local]
        if self._is_distributed:
            ranks = [None] * self.world_size
            dist.all_gather_object(ranks, local)

        payload = {
            'contract': self._contract,
            'run_name': self.run_name,
            'model': self.model_module.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': None if self.scheduler is None else self.scheduler.state_dict(),
            'epoch': self._epoch,
            'batch_offset': self._batch_offset,
            'optimizer_step': self.optimizer_step,
            'micro_step': self.micro_step,
            'best_model_score': self.best_model_score,
            'history': self.history,
            'ranks': ranks
        }
        self._on_rank_zero(lambda: self._atomic_save(payload, self.checkpoint_path))

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Restore an equivalent run with the same data, world size and optimization.

        Parameters
        ----------
        checkpoint_path : str
            Trusted FlowPure checkpoint. Epoch/update limits and logging cadence
            may change; retain the logging directory and its best-weight artifact.
        """
        payload = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        saved = payload.get('contract', {})
        if saved.get('format') != 'flowpure_training_v1':
            raise ValueError("Expected a FlowPure training checkpoint.")

        mutable = {'num_epochs', 'max_optimizer_steps', 'logging_steps', 'progress_bar', 'checkpoint_steps', 'num_workers'}
        for key, value in self._contract.items():
            if key == 'train':
                if {k: v for k, v in value.items() if k not in mutable} != {
                    k: v for k, v in saved[key].items() if k not in mutable
                }:
                    raise ValueError("Checkpoint training settings differ from this trainer.")
            elif saved.get(key) != value:
                raise ValueError(f"Checkpoint `{key}` contract differs from this trainer.")

        offset = payload['batch_offset']
        if not 0 <= offset < self._batches_per_epoch or offset % self.train_config.gradient_accumulation_steps:
            raise ValueError("Checkpoint is not at a valid accumulation boundary.")

        self.model_module.load_state_dict(payload['model'])
        self.optimizer.load_state_dict(payload['optimizer'])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(payload['scheduler'])

        self._epoch = payload['epoch']
        self._batch_offset = offset
        self.optimizer_step = payload['optimizer_step']
        self.micro_step = payload['micro_step']
        self.best_model_score = payload['best_model_score']
        self.history = payload['history']
        self._set_logging_paths(payload['run_name'])
        self._log_header_written = Path(self.logging_path).exists()
        local = payload['ranks'][self.rank]
        self._epoch_state = local['epoch_state']
        torch.set_rng_state(local['torch_rng'])
        if self.device.type == 'cuda':
            torch.cuda.set_rng_state(local['cuda_rng'], self.device)

        self.optimizer.zero_grad(set_to_none=True)
        self._window_images = 0
        self._weights_only_restored = False

    def load_best_model(self, best_model_path: str) -> None:
        """
        Restore inference weights and require a full checkpoint before further training.

        Parameters
        ----------
        best_model_path : str
            Trusted state-dictionary artifact produced by this trainer.
        """
        self._weights_only_restored = True
        self.model_module.load_state_dict(torch.load(best_model_path, map_location=self.device, weights_only=True))
