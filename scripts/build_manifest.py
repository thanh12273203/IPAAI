import argparse
from pathlib import Path
from typing import Union

from src.utils.data import build_nuscenes_manifest, save_scene_split_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a BEVFormer train/model-validation scene manifest.")
    parser.add_argument('--dataroot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--version', choices=['v1.0-trainval'], default='v1.0-trainval')
    parser.add_argument('--subset-size', type=int, default=200)
    parser.add_argument('--validation-fraction', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--official-split', action='store_true', help="Use all 700 official train and 150 official validation scenes instead of a training subset.")
    parser.add_argument('--overwrite', action='store_true', help="Replace an existing output file.")
    return parser.parse_args()


def main(
    dataroot: Union[str, Path],
    output: Path,
    version: str,
    subset_size: int,
    validation_fraction: float,
    seed: int,
    overwrite: bool,
    official_split: bool = False
) -> None:
    manifest = build_nuscenes_manifest(
        dataroot=dataroot,
        dataset_version=version,
        subset_size=subset_size,
        validation_fraction=validation_fraction,
        seed=seed,
        official_split=official_split
    )
    path = save_scene_split_manifest(manifest, output, overwrite=overwrite)

    print(
        f"Saved {len(manifest.selected_scenes)} scenes "
        f"({len(manifest.train_scenes)} train, "
        f"{len(manifest.validation_scenes)} model-validation), "
        f"seed={manifest.seed}: {path}"
    )


if __name__ == '__main__':
    args = parse_args()
    main(
        dataroot=args.dataroot,
        output=args.output,
        version=args.version,
        subset_size=args.subset_size,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        overwrite=args.overwrite,
        official_split=args.official_split
    )
