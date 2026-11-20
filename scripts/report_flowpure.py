import argparse
from pathlib import Path

from src.utils.viz import export_flowpure_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export FlowPure statistics and reference plots for external animation")
    parser.add_argument('--comparison', type=Path, required=True, help="Verified four-sigma comparison JSON")
    parser.add_argument('--output-dir', type=Path, required=True, help="Destination for statistics and figures")
    return parser.parse_args()


def main(comparison: Path, output_dir: Path) -> None:
    result = export_flowpure_report(comparison, output_dir)
    print(f"Reference statistics and plots saved beside {result}")


if __name__ == '__main__':
    args = parse_args()
    main(comparison=args.comparison, output_dir=args.output_dir)
