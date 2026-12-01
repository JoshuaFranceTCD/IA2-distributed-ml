"""pytorchexample: A Flower / PyTorch app."""

from pathlib import Path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from pytorchexample.metrics import (
    plot_accuracy_csv,
    plot_loss_csv,
    plot_superclass_heatmap,
    save_global_accuracy_csv,
    save_superclass_accuracy_csv,
)
from pytorchexample.task import Net, get_num_classes, load_centralized_dataset, test
import time

# Create ServerApp
app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""


    # Read run config
    fraction_evaluate: float = context.run_config["fraction-evaluate"]
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["learning-rate"]
    save_results: bool = context.run_config["save-results"]
    dataset_name: str = context.run_config["dataset"]

    # Load global model
    global_model = Net(num_classes=get_num_classes(dataset_name))
    arrays = ArrayRecord(global_model.state_dict())

    # Initialize FedAvg strategy
    strategy = FedAvg(fraction_evaluate=fraction_evaluate)

    # Starting the timer
    start = time.perf_counter()


    # Start strategy, run FedAvg for `num_rounds`
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=lambda server_round, arrays: global_evaluate(
            server_round, arrays, dataset_name
        ),
    )
    elapsed_time = time.perf_counter() - start
    print(f"Server run time: {elapsed_time:.2f} seconds")
    
    if save_results:
        output_dir = Path.cwd() / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        run_id = context.run_id
        csv_path = output_dir / f"{dataset_name}_global_accuracy_run_{run_id}.csv"
        plot_path = output_dir / f"{dataset_name}_global_accuracy_run_{run_id}.png"
        loss_plot_path = output_dir / f"{dataset_name}_global_loss_run_{run_id}.png"

        save_global_accuracy_csv(result.evaluate_metrics_serverapp, csv_path)
        plot_accuracy_csv(csv_path, plot_path, dataset_name)
        plot_loss_csv(csv_path, loss_plot_path, dataset_name)
        print(f"\nGlobal test accuracy CSV saved to {csv_path}")
        print(f"{dataset_name} test accuracy plot saved to {plot_path}")
        print(f"{dataset_name} test loss plot saved to {loss_plot_path}")
        if dataset_name == "cifar100":
            superclass_csv_path = output_dir / f"cifar100_superclass_accuracy_run_{run_id}.csv"
            superclass_plot_path = output_dir / f"cifar100_superclass_heatmap_run_{run_id}.png"
            save_superclass_accuracy_csv(
                result.evaluate_metrics_serverapp, superclass_csv_path
            )
            plot_superclass_heatmap(superclass_csv_path, superclass_plot_path)
            print(f"CIFAR-100 superclass accuracy CSV saved to {superclass_csv_path}")
            print(f"CIFAR-100 superclass heatmap saved to {superclass_plot_path}")
    else:
        print("\nResult CSV and plot saving is disabled for this run.")

    if context.run_config["save-model"]:
        # Save final model to disk
        print("\nSaving final model to disk...")
        state_dict = result.arrays.to_torch_state_dict()
        torch.save(state_dict, "final_model.pt")



def global_evaluate(
    server_round: int, arrays: ArrayRecord, dataset_name: str = "cifar10"
) -> MetricRecord:
    """Evaluate model on central data."""

    # Load the model and initialize it with the received weights
    model = Net(num_classes=get_num_classes(dataset_name))
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load entire test set
    test_dataloader = load_centralized_dataset(dataset_name)

    # Evaluate the global model on the test set
    if dataset_name == "cifar100":
        test_loss, test_acc, superclass_accuracy = test(
            model, test_dataloader, device, collect_superclass_metrics=True
        )
    else:
        test_loss, test_acc = test(model, test_dataloader, device)

    # Return the evaluation metrics
    metrics = {"accuracy": test_acc, "loss": test_loss}
    if dataset_name == "cifar100":
        metrics.update(
            {
                f"superclass_accuracy_{superclass_id}": value
                for superclass_id, value in superclass_accuracy.items()
            }
        )
    return MetricRecord(metrics)
