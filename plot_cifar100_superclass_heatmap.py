"""Regenerate a CIFAR-100 superclass accuracy heatmap from its long-form CSV."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "quickstart-pytorch"))

from pytorchexample.metrics import plot_superclass_heatmap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Superclass accuracy CSV from a CIFAR-100 run")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output image path (defaults beside the CSV)",
    )
    args = parser.parse_args()
    output_path = args.output or args.csv_path.with_name(
        args.csv_path.stem.replace("superclass_accuracy", "superclass_heatmap") + ".png"
    )
    plot_superclass_heatmap(args.csv_path, output_path)
    print(f"CIFAR-100 superclass heatmap saved to {output_path}")


if __name__ == "__main__":
    main()
