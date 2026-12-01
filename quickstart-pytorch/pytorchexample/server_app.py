"""pytorchexample: A Flower / PyTorch app."""

from pathlib import Path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from pytorchexample.metrics import (
    plot_accuracy_csv,
    plot_loss_csv,
    save_global_accuracy_csv,
)
from pytorchexample.task import Net, load_centralized_dataset, test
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

    # Load global model
    global_model = Net()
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
        evaluate_fn=global_evaluate,
    )
    elapsed_time = time.perf_counter() - start
    print(f"Server run time: {elapsed_time:.2f} seconds")
    
    if save_results:
        output_dir = Path.cwd() / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        run_id = context.run_id
        csv_path = output_dir / f"cifar10_global_accuracy_run_{run_id}.csv"
        plot_path = output_dir / f"cifar10_global_accuracy_run_{run_id}.png"
        loss_plot_path = output_dir / f"cifar10_global_loss_run_{run_id}.png"

        save_global_accuracy_csv(result.evaluate_metrics_serverapp, csv_path)
        plot_accuracy_csv(csv_path, plot_path)
        plot_loss_csv(csv_path, loss_plot_path)
        print(f"\nGlobal test accuracy CSV saved to {csv_path}")
        print(f"CIFAR-10 test accuracy plot saved to {plot_path}")
        print(f"CIFAR-10 test loss plot saved to {loss_plot_path}")
    else:
        print("\nResult CSV and plot saving is disabled for this run.")

    if context.run_config["save-model"]:
        # Save final model to disk
        print("\nSaving final model to disk...")
        state_dict = result.arrays.to_torch_state_dict()
        torch.save(state_dict, "final_model.pt")



def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    """Evaluate model on central data."""

    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load entire test set
    test_dataloader = load_centralized_dataset()

    # Evaluate the global model on the test set
    test_loss, test_acc = test(model, test_dataloader, device)

    # Return the evaluation metrics
    return MetricRecord({"accuracy": test_acc, "loss": test_loss})
