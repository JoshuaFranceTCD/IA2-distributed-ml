"""Plot CIFAR-100 superclass accuracy and global accuracy side by side."""

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "quickstart-pytorch" / "output"
sys.path.insert(0, str(PROJECT_ROOT / "quickstart-pytorch"))

from pytorchexample.task import CIFAR100_SUPERCLASS_NAMES  # noqa: E402


def latest_superclass_csv() -> Path:
    """Find the newest saved CIFAR-100 superclass result file."""
    candidates = list(OUTPUT_DIR.glob("cifar100_superclass_accuracy_run_*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No CIFAR-100 superclass CSV found in {OUTPUT_DIR}. Run Task 4 first."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def read_heatmap_data(csv_path: Path) -> tuple[list[int], list[list[float]]]:
    """Read long-form superclass CSV into a round-by-superclass matrix."""
    values: dict[tuple[int, str], float] = {}
    rounds: set[int] = set()
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"Round", "Superclass", "Accuracy"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            server_round = int(row["Round"])
            superclass = row["Superclass"]
            if superclass not in CIFAR100_SUPERCLASS_NAMES:
                raise ValueError(f"Unknown CIFAR-100 superclass {superclass!r} in {csv_path}")
            rounds.add(server_round)
            values[(server_round, superclass)] = float(row["Accuracy"])

    sorted_rounds = sorted(rounds)
    if not sorted_rounds:
        raise ValueError(f"No superclass accuracy values found in {csv_path}")
    matrix = [
        [values.get((server_round, name), float("nan")) for server_round in sorted_rounds]
        for name in CIFAR100_SUPERCLASS_NAMES
    ]
    if any(math.isnan(value) for row in matrix for value in row):
        raise ValueError(f"{csv_path} does not contain every superclass for every round")
    return sorted_rounds, matrix


def read_global_accuracy(csv_path: Path) -> tuple[list[int], list[float]]:
    """Read centralized CIFAR-100 test accuracy by round."""
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"Round", "Test Accuracy"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {', '.join(sorted(missing))}")
        rows = sorted(reader, key=lambda row: int(row["Round"]))
    if not rows:
        raise ValueError(f"No accuracy values found in {csv_path}")
    return (
        [int(row["Round"]) for row in rows],
        [float(row["Test Accuracy"]) for row in rows],
    )


def plot_results(superclass_csv: Path, accuracy_csv: Path, output_path: Path) -> None:
    """Create the side-by-side heatmap and overall accuracy figure."""
    rounds, matrix = read_heatmap_data(superclass_csv)
    accuracy_rounds, accuracy = read_global_accuracy(accuracy_csv)

    fig, (heat_ax, accuracy_ax) = plt.subplots(
        1, 2, figsize=(17, 7), gridspec_kw={"width_ratios": [1.55, 1]}, layout="constrained"
    )
    heat = heat_ax.imshow(
        matrix, aspect="auto", interpolation="nearest", cmap="viridis", vmin=0, vmax=1
    )
    heat_ax.set_title("Fine-class test accuracy by superclass")
    heat_ax.set_xlabel("Federated round")
    heat_ax.set_ylabel("Superclass")
    heat_ax.set_yticks(range(len(CIFAR100_SUPERCLASS_NAMES)))
    heat_ax.set_yticklabels(
        [name.replace("_", " ") for name in CIFAR100_SUPERCLASS_NAMES], fontsize=8
    )
    tick_step = max(1, len(rounds) // 10)
    tick_positions = list(range(0, len(rounds), tick_step))
    heat_ax.set_xticks(tick_positions)
    heat_ax.set_xticklabels([rounds[index] for index in tick_positions])
    colorbar = fig.colorbar(heat, ax=heat_ax, pad=0.02)
    colorbar.set_label("Fine-class accuracy")
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))

    accuracy_ax.plot(
        accuracy_rounds, accuracy, color="#2563eb", linewidth=2, marker="o", markersize=3
    )
    accuracy_ax.axhline(
        0.01, color="#dc2626", linestyle="--", linewidth=1.3, label="Random chance (1%)"
    )
    accuracy_ax.set_title("Overall CIFAR-100 test accuracy")
    accuracy_ax.set_xlabel("Federated round")
    accuracy_ax.set_ylabel("Test accuracy")
    accuracy_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    accuracy_ax.set_xlim(left=0)
    accuracy_ax.set_ylim(0, min(1.0, max(0.2, (max(accuracy) // 0.1 + 1) / 10 + 0.05)))
    accuracy_ax.grid(True, alpha=0.3)
    accuracy_ax.legend()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "superclass_csv",
        nargs="?",
        type=Path,
        help="Superclass CSV; defaults to the newest CIFAR-100 run in quickstart-pytorch/output",
    )
    parser.add_argument("--accuracy-csv", type=Path, help="Matching global accuracy CSV")
    parser.add_argument("--output", type=Path, help="Output PNG path")
    args = parser.parse_args()

    superclass_csv = args.superclass_csv or latest_superclass_csv()
    run_id = superclass_csv.stem.removeprefix("cifar100_superclass_accuracy_run_")
    accuracy_csv = args.accuracy_csv or superclass_csv.with_name(
        f"cifar100_global_accuracy_run_{run_id}.csv"
    )
    output_path = args.output or superclass_csv.with_name(
        f"task4_cifar100_results_run_{run_id}.png"
    )
    plot_results(superclass_csv, accuracy_csv, output_path)
    print(f"Task 4 CIFAR-100 result figure saved to {output_path}")


if __name__ == "__main__":
    main()
