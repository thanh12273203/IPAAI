from typing import Any, Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..engine import Trainer


class BaseCallback:
    """
    Define no-op lifecycle hooks that trainer callbacks may override.
    """

    def on_train_begin(self, trainer: 'Trainer', logs: Optional[Dict[str, float]] = None) -> None:
        pass

    def on_train_end(self, trainer: 'Trainer', logs: Optional[Dict[str, float]] = None) -> None:
        pass

    def on_epoch_begin(self, epoch: int, trainer: 'Trainer', logs: Optional[Dict[str, float]] = None) -> None:
        pass

    def on_epoch_end(self, epoch: int, trainer: 'Trainer', logs: Optional[Dict[str, float]] = None) -> None:
        pass

    def on_batch_begin(self, batch: int, trainer: 'Trainer', logs: Optional[Dict[str, float]] = None) -> None:
        pass

    def on_batch_end(self, batch: int, trainer: 'Trainer', logs: Optional[Dict[str, float]] = None) -> None:
        pass


class EarlyStopping(BaseCallback):
    """
    Stop training after sustained lack of improvement in a monitored value.

    Parameters
    ----------
    monitor : str
        Log field used to measure improvement.
    mode : str
        Whether lower ('min') or higher ('max') values are better.
    patience : int
        Number of non-improving events tolerated before the next event stops.
    min_delta : float
        Minimum change required to count as improvement.
    restore_best_weights : bool
        Restore the best observed weights at training end after resumable
        checkpoints are saved. The restored model is for inference; load a
        checkpoint before continuing training or saving training state.

    Notes
    -----
    BEVFormer checkpoints retain `should_stop` and `wait`. To deliberately
    continue a stopped run, clear `should_stop` and reset `wait` after loading.
    Best score and best weights can be retained for subsequent comparisons.
    """

    def __init__(
        self,
        monitor: str = 'val_loss',
        mode: str = 'min',
        patience: int = 5,
        min_delta: float = 0.0,
        restore_best_weights: bool = True
    ) -> None:
        self.monitor = monitor
        self.mode = mode  # 'min' (default, for loss) or 'max' (for accuracy)
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_score = None
        self.wait = 0
        self.stopped_epoch = 0
        self.should_stop = False
        self.best_weights = None

    def _is_improvement(self, current: float) -> bool:
        if self.best_score is None:
            return True

        if self.mode == 'min':
            return current < self.best_score - self.min_delta
        elif self.mode == 'max':
            return current > self.best_score + self.min_delta
        else:
            raise ValueError(f"Mode '{self.mode}' not supported.")

    def on_epoch_end(
        self,
        epoch: int,
        trainer: 'Trainer',
        logs: Optional[Dict[str, Any]] = None
    ) -> None:
        if logs is None:
            return

        current = logs.get(self.monitor)
        if current is None:
            return

        if self._is_improvement(current):
            self.best_score = current
            self.wait = 0
            if self.restore_best_weights and trainer is not None:
                self.best_weights = {
                    k: v.cpu().clone()
                    for k, v in trainer.model.state_dict().items()
                }
        else:
            self.wait += 1

        if self.wait > self.patience:
            self.stopped_epoch = epoch
            self.should_stop = True
            print(
                f"Early stopping at epoch {epoch + 1}. "
                f"Best {self.monitor}: {self.best_score:.4f}"
            )

    def on_train_end(self, trainer: 'Trainer', logs: Optional[Dict[str, float]] = None) -> None:
        if self.should_stop and self.restore_best_weights and self.best_weights is not None:
            trainer._restore_inference_weights(self.best_weights)


CALLBACK_REGISTRY = {
    'early_stopping': EarlyStopping
    # Add more callbacks here as needed
}
