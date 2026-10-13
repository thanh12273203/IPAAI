import argparse
from pathlib import Path
from typing import Sequence

from src.engine import report_pgd_repeats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify paired PGD repeats and report variability")
    parser.add_argument('--roots', type=Path, nargs='+', required=True, help="Completed sweep artifact directories")
    parser.add_argument('--output-path', type=Path, required=True, help="Output JSON path; a CSV is also saved")
    parser.add_argument('--baseline', default='baseline_20', help="Variant used for paired mAP differences")
    return parser.parse_args()


def main(roots: Sequence[Path], output_path: Path, baseline: str = 'baseline_20') -> None:
    result = report_pgd_repeats(roots, output_path, baseline)
    print(f"Repeat comparison saved to {result}")


if __name__ == '__main__':
    args = parse_args()
    main(roots=args.roots, output_path=args.output_path, baseline=args.baseline)
