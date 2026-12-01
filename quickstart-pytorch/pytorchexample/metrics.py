"""Export and plot centralized evaluation results from a Flower run."""

import csv
from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
from flwr.app import MetricRecord
from matplotlib.ticker import PercentFormatter

from pytorchexample.task import CIFAR100_SUPERCLASS_NAMES


def save_global_accuracy_csv(
    server_metrics: Mapping[int, MetricRecord], csv_path: Path
) -> None:
    """Write per-round centralized accuracy from Flower's result object."""
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["Round", "Test Accuracy", "Test Loss"])
        for server_round, metrics in sorted(server_metrics.items()):
            writer.writerow([server_round, metrics["accuracy"], metrics["loss"]])


def save_superclass_accuracy_csv(
    server_metrics: Mapping[int, MetricRecord], csv_path: Path
) -> None:
    """Write per-round CIFAR-100 fine-class accuracy grouped by superclass."""
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["Round", "Superclass", "Accuracy"])
        for server_round, metrics in sorted(server_metrics.items()):
            for superclass_id, name in enumerate(CIFAR100_SUPERCLASS_NAMES):
                key = f"superclass_accuracy_{superclass_id}"
                writer.writerow([server_round, name, metrics[key]])


def plot_superclass_heatmap(csv_path: Path, plot_path: Path) -> None:
    """Plot CIFAR-100 fine-class accuracy grouped by superclass and round."""
    values: dict[tuple[int, str], float] = {}
    rounds: set[int] = set()
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            server_round = int(row["Round"])
            rounds.add(server_round)
            values[(server_round, row["Superclass"])] = float(row["Accuracy"])

    if not values:
        raise ValueError(f"No superclass accuracy values found in {csv_path}")

    sorted_rounds = sorted(rounds)
    matrix = [
        [values.get((server_round, name), float("nan")) for server_round in sorted_rounds]
        for name in CIFAR100_SUPERCLASS_NAMES
    ]
    fig, ax = plt.subplots(figsize=(13, 7), layout="constrained")
    image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap="viridis", vmin=0, vmax=1)
    ax.set_title("CIFAR-100 fine-class accuracy by superclass")
    ax.set_xlabel("Federated round")
    ax.set_ylabel("Superclass")
    ax.set_yticks(range(len(CIFAR100_SUPERCLASS_NAMES)))
    ax.set_yticklabels([name.replace("_", " ") for name in CIFAR100_SUPERCLASS_NAMES], fontsize=8)
    tick_step = max(1, len(sorted_rounds) // 10)
    tick_positions = list(range(0, len(sorted_rounds), tick_step))
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([sorted_rounds[index] for index in tick_positions])
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Fine-class test accuracy")
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)


def plot_accuracy_csv(
    csv_path: Path, plot_path: Path, dataset_name: str = "cifar10"
) -> None:
    """Create a dataset-specific test-accuracy plot from a saved CSV file."""
    rounds: list[int] = []
    accuracies: list[float] = []
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            rounds.append(int(row["Round"]))
            accuracies.append(float(row["Test Accuracy"]))

    if not rounds:
        raise ValueError(f"No accuracy values found in {csv_path}")

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.plot(rounds, accuracies, color="#2563eb", linewidth=2, marker="o", markersize=3)
    ax.set_title(dataset_name.upper().replace("CIFAR", "CIFAR-"))
    ax.set_xlabel("Round")
    ax.set_ylabel("Test Accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlim(left=0)
    ax.set_ylim(0, min(1.0, max(0.65, (max(accuracies) // 0.1 + 1) / 10 + 0.05)))
    ax.grid(True, alpha=0.3)
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)


def plot_loss_csv(
    csv_path: Path, plot_path: Path, dataset_name: str = "cifar10"
) -> None:
    """Create a dataset-specific test-loss plot from a saved CSV file."""
    rounds: list[int] = []
    losses: list[float] = []
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if "Test Loss" not in (reader.fieldnames or []):
            raise ValueError(f"No Test Loss column found in {csv_path}")
        for row in reader:
            rounds.append(int(row["Round"]))
            losses.append(float(row["Test Loss"]))

    if not rounds:
        raise ValueError(f"No loss values found in {csv_path}")

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.plot(rounds, losses, color="#dc2626", linewidth=2, marker="o", markersize=3)
    ax.set_title(dataset_name.upper().replace("CIFAR", "CIFAR-"))
    ax.set_xlabel("Round")
    ax.set_ylabel("Test Loss")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
