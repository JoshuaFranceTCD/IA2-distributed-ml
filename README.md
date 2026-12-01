# IA2-distributed-ml

## Run the Task 1 baseline on Windows

Use Python 3.12 (recommended) or 3.11.Lab 10 instructions caution against Python 3.13 or newer.
From the repository root, create and activate a virtual environment, install the
Flower app and its dependencies, set the runtime variable, then start the run:

The examples use a learning rate of `0.01` and leave `local-epochs` unset, so the
app uses its default of 1 local epoch.

```powershell
cd quickstart-pytorch
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
$env:FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION = "1"
flwr run . local --stream `
    --run-config "num-server-rounds=30 learning-rate=0.01 fraction-evaluate=0.5" `
    --federation-config "num-supernodes=10"
```

## Run CIFAR-100

CIFAR-10 is the default dataser. To run the same Flower app on CIFAR-100, add
`dataset="cifar100"` to the run configuration. The app uses CIFAR-100's 100 fine
labels and saves outputs with a `cifar100_` prefix, separate from CIFAR-10 runs.
Keep the remaining run settings equal to the Task 1 baseline when using this as
the additional-dataset experiment:

```powershell
flwr run . local --stream `
    --run-config 'num-server-rounds=30 learning-rate=0.01 fraction-evaluate=0.5 dataset="cifar100"' `
    --federation-config "num-supernodes=10"
```

Each CIFAR-100 run also writes a long-form superclass-accuracy CSV and a
superclass-by-round heatmap. To regenerate the heatmap from the CSV:

```powershell
python plot_cifar100_superclass_heatmap.py quickstart-pytorch\output\cifar100_superclass_accuracy_run_<run-id>.csv
```

Omitting `dataset` selects CIFAR-10. The optional values currently supported are
`cifar10` and `cifar100`.

`pip install -e .` installs the dependencies listed in `quickstart-pytorch/pyproject.toml`
and the `pytorchexample` app. The environment variable tells Flower not to reinstall
those dependencies at run time. Flower may keep its managed local SuperLink running
between commands, so if it was already started, stop it before setting the variable
and starting the run:

```powershell
Get-CimInstance Win32_Process |
    Where-Object { $_.CommandLine -like '*flower-superlink*--port 39091*' } |
    Select-Object ProcessId, CommandLine
```

If that lists the managed SuperLink, stop it by its displayed process ID, then set
the variable and start the run:

```powershell
Stop-Process -Id <ProcessId>
$env:FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION = "1"
flwr run . local --stream `
    --run-config "num-server-rounds=30 learning-rate=0.01 fraction-evaluate=0.5" `
    --federation-config "num-supernodes=10"
```

Run these commands in the same PowerShell window. The run configuration uses 30
server rounds, the default of 1 local epoch, learning rate 0.01, evaluation fraction
0.5, and 10 simulated clients for the IID baseline.

## Run outputs

After training finishes, the server saves its centralized CIFAR-10 test accuracy
and loss for round 0 and every completed round to a run-specific CSV, then creates
separate accuracy and loss PNG plots. The output paths are printed in the Flower
run output. To regenerate a plot later, pass the CSV path to the corresponding
helper script from the repository root:

```powershell
python plot_task1.py quickstart-pytorch\output\cifar10_global_accuracy_run_<run-id>.csv
```

Result saving is enabled by default. To skip the results CSV and both plots for a
run, add `save-results=false` to `--run-config`; use `save-results=true` to enable
them explicitly. This setting does not affect model checkpoint saving.

```powershell
flwr run . local --stream `
    --run-config "num-server-rounds=30 learning-rate=0.01 fraction-evaluate=0.5 save-results=false" `
    --federation-config "num-supernodes=10"
```

## Task 3: compare IID and non-IID data

The app accepts `data-partition="iid"` (the default) or
`data-partition="dirichlet-0.1"`, `data-partition="dirichlet-0.5"`, or
`data-partition="dirichlet-1.0"`. Run experiments with the same settings and
10 clients, changing only this option. Start each command from the
`quickstart-pytorch` directory in the same PowerShell window where the environment
is activated and the Flower runtime variable is set.

IID run:

```powershell
flwr run . local --stream `
    --run-config 'num-server-rounds=30 learning-rate=0.01 fraction-evaluate=0.5 data-partition="iid"' `
    --federation-config "num-supernodes=10"
```

Non-IID run (label-based Dirichlet, alpha 0.5):

```powershell
flwr run . local --stream `
    --run-config 'num-server-rounds=30 learning-rate=0.91 fraction-evaluate=0.5 data-partition="dirichlet-0.5"' `
    --federation-config "num-supernodes=10"
```

Record each run ID and the CSV/PNG paths printed when it finishes. Compare the
centralized test accuracy and loss plots. All other model, training, evaluation,
and per-client validation settings remain the Task 1 baseline settings.

Non-IID run (label-based Dirichlet, alpha 1.0):

```powershell
flwr run . local --stream `
    --run-config 'num-server-rounds=30 learning-rate=0.01 fraction-evaluate=0.5 data-partition="dirichlet-1.0"' `
    --federation-config "num-supernodes=10"
```

Non-IID run (label-based Dirichlet, alpha 0.1):

```powershell
flwr run . local --stream `
    --run-config 'num-server-rounds=30 learning-rate=0.01 fraction-evaluate=0.5 data-partition="dirichlet-0.1"' `
    --federation-config "num-supernodes=10"
```
