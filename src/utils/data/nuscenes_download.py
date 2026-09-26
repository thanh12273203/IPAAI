import re
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from typing import Dict
from urllib.parse import unquote, urlsplit

from .nuscenes_dataset import CAMERA_CHANNELS
from .nuscenes_metadata import iter_metadata_records


_ARCHIVE_NAME = re.compile(r'v1\.0-trainval(?:_meta|(?:0[1-9]|10)_(?:keyframes|blobs))\.tgz')
_TABLES = (
    'attribute', 'calibrated_sensor', 'category', 'ego_pose', 'instance', 'log',
    'map', 'sample', 'sample_annotation', 'sample_data', 'scene', 'sensor', 'visibility'
)


def _destination(root: Path, name: str) -> Path:
    relative = PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts or '\\' in name:
        raise ValueError("Archive or metadata contains an unsafe path.")

    destination = root.joinpath(*relative.parts)
    if not destination.resolve().is_relative_to(root.resolve()):
        raise ValueError("Archive destination escapes the dataset directory.")

    return destination


def extract_nuscenes_archive(archive: Path, dataroot: Path) -> int:
    """
    Extract trainval metadata, maps and keyframes, excluding sensor sweeps.

    Parameters
    ----------
    archive : Path
        Official metadata or sensor tar archive.
    dataroot : Path
        Dataset root shared by every archive.

    Returns
    -------
    int
        Number of selected regular files, including existing same-size files.
        Each new file is written atomically; incomplete files can be retried.
    """
    count = 0
    with tarfile.open(archive, 'r|gz') as stream:
        for member in stream:
            destination = _destination(dataroot, member.name)
            parts = PurePosixPath(member.name).parts
            if not parts:
                continue
            if member.issym() or member.islnk():
                raise ValueError("Dataset archives must not contain symbolic or hard links.")
            if not member.isfile() or parts[0] not in ('samples', 'maps', 'v1.0-trainval', 'LICENSE'):
                continue

            count += 1
            if destination.is_file() and destination.stat().st_size == member.size:
                continue

            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + '.extract-part')
            if temporary.is_symlink():
                raise ValueError("Extraction temporary path must not be a symbolic link.")

            with stream.extractfile(member) as source, temporary.open('wb') as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)

            if temporary.stat().st_size != member.size:
                raise ValueError("Extracted file size does not match the archive.")

            temporary.replace(destination)

    if count == 0:
        raise ValueError("Archive contains no recognized nuScenes trainval files.")

    return count


def download_nuscenes_archives(urls_file: Path, dataroot: Path, archive_dir: Path, remove_archives: bool = False) -> None:
    """
    Download official archive links with curl resume support and extract them.

    Parameters
    ----------
    urls_file : Path
        Private text file with one HTTPS archive URL per line. Blank lines and
        comments starting with `#` are ignored. Obtain links after signing in.
    dataroot : Path
        Destination for merged metadata, maps and keyframe sensor directories.
    archive_dir : Path
        Cache for downloads and resumable `.part` files.
    remove_archives : bool
        Delete each downloaded archive after successful extraction to save space.
        A later invocation downloads deleted archives again.
    """
    if shutil.which('curl') is None:
        raise RuntimeError("Install curl before downloading nuScenes.")

    entries = []
    names = set()
    for line in urls_file.read_text().splitlines():
        url = line.strip()
        if not url or url.startswith('#'):
            continue

        parsed = urlsplit(url)
        name = PurePosixPath(unquote(parsed.path)).name
        if parsed.scheme != 'https' or not parsed.netloc or not _ARCHIVE_NAME.fullmatch(name):
            raise ValueError("Expected HTTPS links to official v1.0-trainval metadata or numbered sensor archives.")
        if name in names or any(character in url for character in ('\r', '\n', '\x00')):
            raise ValueError("Download list contains duplicate names or invalid URL characters.")

        entries.append((name, url))
        names.add(name)

    if not entries:
        raise ValueError("The download URL file is empty.")

    archive_dir.mkdir(parents=True, exist_ok=True)
    for name, url in sorted(entries, key=lambda entry: ('_meta' not in entry[0], entry[0])):
        archive = archive_dir / name
        partial = archive.with_name(name + '.part')
        if not archive.exists():
            print(f"Downloading {name} (resuming when possible)", flush=True)
            escaped = url.replace('\\', '\\\\').replace('"', '\\"')
            result = subprocess.run(
                [
                    'curl', '--disable', '--fail', '--location', '--proto', '=https',
                    '--proto-redir', '=https', '--retry', '5', '--connect-timeout', '30',
                    '--speed-limit', '1024', '--speed-time', '120', '--continue-at', '-',
                    '--output', str(partial), '--config', '-'
                ],
                input=f'url = "{escaped}"\n',
                text=True,
                check=False
            )
            if result.returncode:
                raise RuntimeError(
                    f"Download failed for {name}; partial data is retained. "
                    "Refresh expired links in the URL file and rerun."
                )

            partial.replace(archive)

        print(f"Extracting {name}", flush=True)
        try:
            count = extract_nuscenes_archive(archive, dataroot)
        except (tarfile.TarError, EOFError) as error:
            raise ValueError(f"Invalid or incomplete archive {archive}; remove it and retry with a fresh link.") from error

        print(f"Prepared {count} files from {name}", flush=True)
        if remove_archives:
            archive.unlink()


def verify_nuscenes_download(dataroot: Path) -> Dict[str, int]:
    """
    Check metadata and all annotated camera/LiDAR keyframe paths without images.

    Parameters
    ----------
    dataroot : Path
        Dataset root containing `v1.0-trainval/` and `samples/`.

    Returns
    -------
    Dict[str, int]
        Annotated sample and required sensor-file counts. Missing, empty or
        duplicate keyframe files fail validation. File contents are not hashed.
    """
    metadata = dataroot / 'v1.0-trainval'
    for table in _TABLES:
        path = metadata / f'{table}.json'
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty metadata table: {path}")

    sensors = {record['token']: record['channel'] for record in iter_metadata_records(metadata / 'sensor.json')}
    channels = {
        record['token']: sensors[record['sensor_token']]
        for record in iter_metadata_records(metadata / 'calibrated_sensor.json')
    }
    required = set(CAMERA_CHANNELS + ('LIDAR_TOP',))
    samples = {record['token']: set() for record in iter_metadata_records(metadata / 'sample.json')}
    if not samples:
        raise ValueError("The sample metadata table is empty.")

    count = 0
    for record in iter_metadata_records(metadata / 'sample_data.json'):
        if not record['is_key_frame']:
            continue

        channel = channels[record['calibrated_sensor_token']]
        if channel not in required:
            continue

        path = _destination(dataroot, record['filename'])
        if PurePosixPath(record['filename']).parts[:2] != ('samples', channel):
            raise ValueError("Keyframe sensor path does not match the expected samples/channel layout.")
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty keyframe file: {path}")

        seen = samples[record['sample_token']]
        if channel in seen:
            raise ValueError("Duplicate keyframe sensor record for an annotated sample.")

        seen.add(channel)
        count += 1

    if any(seen != required for seen in samples.values()):
        raise ValueError("Some annotated samples lack all six cameras and LIDAR_TOP.")

    return {'samples': len(samples), 'required_sensor_files': count}
