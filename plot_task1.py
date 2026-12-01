"""Plot Task 1 run results, or compare the 0.01 baseline with LR 0.001."""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "quickstart-pytorch"))

from pytorchexample.metrics import (  # noqa: E402
    plot_accuracy_csv,
    plot_loss_csv,
)

OUTPUT_DIR = PROJECT_ROOT / "quickstart-pytorch" / "output"
BASELINE_CSV = OUTPUT_DIR / (
    "BASELINE cifar10_global_accuracy_run_1058394295201090998.csv"
)
LOW_LR_CSV = OUTPUT_DIR / (
    "0.001 LR cifar10_global_accuracy_run_13550927134330227662.csv"
)


def read_accuracy(csv_path: Path) -> tuple[list[int], list[float]]:
    rounds: list[int] = []
    accuracies: list[float] = []
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            rounds.append(int(row["Round"]))
            accuracies.append(float(row["Test Accuracy"]))
    if not rounds:
        raise ValueError(f"No accuracy values found in {csv_path}")
    return rounds, accuracies


def plot_lr_comparison(baseline_csv: Path, low_lr_csv: Path, output_path: Path) -> None:
    baseline_rounds, baseline_accuracy = read_accuracy(baseline_csv)
    low_lr_rounds, low_lr_accuracy = read_accuracy(low_lr_csv)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.plot(baseline_rounds, baseline_accuracy, linewidth=2, marker=".",
            label="Baseline (learning rate 0.01)")
    ax.plot(low_lr_rounds, low_lr_accuracy, linewidth=2, marker=".",
            label="Learning rate 0.001")
    ax.axhline(0.5, color="#dc2626", linestyle="--", linewidth=1.8,
               label="Target accuracy (50%)")
    ax.set_title("CIFAR-10 test accuracy: baseline vs learning rate 0.001")
    ax.set_xlabel("Round")
    ax.set_ylabel("Test accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlim(left=0)
    ax.set_ylim(0, 0.7)
    ax.grid(True, alpha=0.3)
    ax.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_path",
        type=Path,
        nargs="?",
        help="Optional single-run CSV; omit it to create the baseline vs 0.001 comparison",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        help="Output filename prefix for a single-run plot",
    )
    parser.add_argument("--baseline-csv", type=Path, default=BASELINE_CSV)
    parser.add_argument("--low-lr-csv", type=Path, default=LOW_LR_CSV)
    parser.add_argument(
        "--comparison-output",
        type=Path,
        default=PROJECT_ROOT / "task1_baseline_vs_001.png",
    )
    args = parser.parse_args()

    if args.csv_path is None:
        plot_lr_comparison(args.baseline_csv, args.low_lr_csv, args.comparison_output)
        print(f"Comparison plot saved to {args.comparison_output}")
        return

    prefix = args.output_prefix or args.csv_path.with_suffix("")
    accuracy_path = prefix.with_name(f"{prefix.name}.png")
    loss_path = prefix.with_name(f"{prefix.name}_loss.png")
    plot_accuracy_csv(args.csv_path, accuracy_path)
    plot_loss_csv(args.csv_path, loss_path)
    print(f"Accuracy plot saved to {accuracy_path}")
    print(f"Loss plot saved to {loss_path}")


if __name__ == "__main__":
    main()
