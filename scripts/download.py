import argparse
from pathlib import Path
from typing import Optional

from src.utils.data import (
    build_nuscenes_manifest,
    download_nuscenes_archives,
    load_scene_split_manifest,
    save_scene_split_manifest,
    validate_scene_split_manifest,
    verify_nuscenes_download
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and prepare nuScenes trainval keyframes for this pipeline.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--urls-file', type=Path, help="Private text file of authenticated HTTPS archive links, one per line.")
    source.add_argument('--verify-only', action='store_true', help="Check an existing installation and prepare its scene manifest.")
    parser.add_argument('--dataroot', type=Path, default=Path('data'))
    parser.add_argument('--archive-dir', type=Path, help="Download cache; defaults to DATAROOT/.downloads.")
    parser.add_argument('--remove-archives', action='store_true', help="Delete downloaded archives after extraction.")
    parser.add_argument('--manifest', type=Path, default=Path('configs/bevformer_lite_180train_20val/scenes.json'))
    return parser.parse_args()


def main(
    urls_file: Optional[Path],
    verify_only: bool,
    dataroot: Path,
    archive_dir: Optional[Path],
    remove_archives: bool,
    manifest: Path
) -> None:
    if not verify_only:
        download_nuscenes_archives(
            urls_file=urls_file,
            dataroot=dataroot,
            archive_dir=archive_dir or dataroot / '.downloads',
            remove_archives=remove_archives
        )

    print("Verifying trainval metadata and all camera/LiDAR keyframes...", flush=True)
    counts = verify_nuscenes_download(dataroot)
    if manifest.exists():
        selection = load_scene_split_manifest(manifest)
    else:
        selection = build_nuscenes_manifest(
            dataroot=dataroot,
            subset_size=200,
            validation_fraction=0.1,
            seed=42
        )
        save_scene_split_manifest(selection, manifest)

    validate_scene_split_manifest(selection)
    if (
        selection.dataset_version != 'v1.0-trainval'
        or len(selection.train_scenes) != 180
        or len(selection.validation_scenes) != 20
        or selection.seed != 42
    ):
        raise ValueError("Existing manifest differs from the notebooks' 180/20, seed-42 setup; it was not overwritten.")

    print(f"Ready: {counts['samples']} keyframes, {counts['required_sensor_files']} camera/LiDAR files.")
    print(f"Dataset: {dataroot.resolve()} | Scene manifest: {manifest}")


if __name__ == '__main__':
    args = parse_args()
    main(
        urls_file=args.urls_file,
        verify_only=args.verify_only,
        dataroot=args.dataroot,
        archive_dir=args.archive_dir,
        remove_archives=args.remove_archives,
        manifest=args.manifest
    )
