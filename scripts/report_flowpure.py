import argparse
from pathlib import Path
from typing import Optional

from src.utils.viz import export_flowpure_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export FlowPure statistics and reference plots for external animation")
    parser.add_argument('--comparison', type=Path, required=True, help="Verified FlowPure comparison JSON")
    parser.add_argument('--output-dir', type=Path, required=True, help="Destination for statistics and figures")
    parser.add_argument('--latency', type=Path, help="Optional controlled latency benchmark JSON")
    parser.add_argument('--selection', type=Path, help="Optional frozen development selection JSON")
    return parser.parse_args()


def main(
    comparison: Path,
    output_dir: Path,
    latency: Optional[Path] = None,
    selection: Optional[Path] = None
) -> None:
    result = export_flowpure_report(
        comparison,
        output_dir,
        latency_path=latency,
        selection_path=selection
    )
    print(f"Reference statistics and plots saved beside {result}")


if __name__ == '__main__':
    args = parse_args()
    main(
        comparison=args.comparison,
        output_dir=args.output_dir,
        latency=args.latency,
        selection=args.selection
    )
