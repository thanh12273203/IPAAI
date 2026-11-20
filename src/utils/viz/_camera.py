from typing import Optional, Sequence, Tuple

from ..data import CAMERA_CHANNELS

CAMERA_DISPLAY_ORDER = (
    'CAM_FRONT_LEFT',
    'CAM_FRONT',
    'CAM_FRONT_RIGHT',
    'CAM_BACK_RIGHT',
    'CAM_BACK',
    'CAM_BACK_LEFT'
)


def _camera_indices(count: int, names: Optional[Sequence[str]] = None) -> Tuple[int, ...]:
    if count != 6:
        return tuple(range(count))

    names = tuple(names) if names is not None else CAMERA_CHANNELS
    if set(names) != set(CAMERA_DISPLAY_ORDER):
        return tuple(range(count))

    return tuple(names.index(name) for name in CAMERA_DISPLAY_ORDER)
