import math
from dataclasses import dataclass
from typing import Tuple

from .serialization import JsonConfig


@dataclass(frozen=True)
class DataConfig(JsonConfig):
    """
    Reproducible image, loader, and current-ego target settings.

    Parameters
    ----------
    dataroot : str
        Installed nuScenes root; acquisition is separate from batch loading.
    manifest_path : str
        Persisted scene manifest identifying the experiment split.
    center_range : Tuple[float, ...]
        xmin, ymin, zmin, xmax, ymax, zmax in reference-ego meters.
        Centers outside this half-open range are excluded from training targets.

    filter_empty_boxes : bool
        Require at least one LiDAR or radar point per annotation in the dataset.

    Notes
    -----
    Box encoding v1 is normalized xyz, log(wlh / 1 meter), sin(yaw),
    cos(yaw). Velocity is not enabled. Zero-sensor-point annotations are
    excluded by default, following the official training validity flag.
    """

    dataroot: str = 'data'
    manifest_path: str = 'data/manifests/bevformer.json'
    history_frames: int = 3
    image_size: Tuple[int, int] = (450, 800)
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    center_range: Tuple[float, ...] = (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0)
    batch_size: int = 1
    num_workers: int = 0
    pin_memory: bool = False
    seed: int = 42
    box_encoding: str = 'ego_xyz_logwlh_sincos_v1'
    filter_empty_boxes: bool = True

    def __post_init__(self) -> None:
        if type(self.filter_empty_boxes) is not bool:
            raise ValueError("`filter_empty_boxes` must be Boolean.")

        for name in ('image_size', 'mean', 'std', 'center_range'):
            object.__setattr__(self, name, tuple(getattr(self, name)))

        for name in ('history_frames', 'batch_size', 'num_workers', 'seed'):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer.")

        if not 0 <= self.history_frames <= 3 or self.batch_size < 1 or self.num_workers < 0:
            raise ValueError("Invalid history length, batch size, or worker count.")
        if len(self.image_size) != 2 or any(type(x) is not int or x < 1 for x in self.image_size):
            raise ValueError("Image size must contain two positive integers.")
        if len(self.mean) != 3 or len(self.std) != 3 or not all(math.isfinite(x) for x in self.mean + self.std):
            raise ValueError("Normalization requires three finite means and standard deviations.")
        if any(x <= 0 for x in self.std):
            raise ValueError("Standard deviations must be positive.")
        if len(self.center_range) != 6 or not all(math.isfinite(x) for x in self.center_range):
            raise ValueError("Center range must contain six finite bounds.")
        if any(self.center_range[i] >= self.center_range[i + 3] for i in range(3)):
            raise ValueError("Center range must have positive extents.")
        if self.box_encoding != 'ego_xyz_logwlh_sincos_v1':
            raise ValueError("Unsupported box encoding.")
