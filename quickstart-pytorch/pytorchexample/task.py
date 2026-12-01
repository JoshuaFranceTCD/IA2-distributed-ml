"""pytorchexample: A Flower / PyTorch app."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import DirichletPartitioner, IidPartitioner
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor


class Net(nn.Module):
    """Model (simple CNN adapted from 'PyTorch: A 60 Minute Blitz')"""

    def __init__(self, num_classes: int = 10):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


fds = {}  # Cache FederatedDataset instances by dataset and partition configuration

DATASETS = {
    "cifar10": {"hub_id": "uoft-cs/cifar10", "label_column": "label", "num_classes": 10},
    "cifar100": {"hub_id": "uoft-cs/cifar100", "label_column": "fine_label", "num_classes": 100},
}

CIFAR100_SUPERCLASS_NAMES = [
    "aquatic_mammals", "fish", "flowers", "food_containers",
    "fruit_and_vegetables", "household_electrical_devices",
    "household_furniture", "insects", "large_carnivores",
    "large_man-made_outdoor_things", "large_natural_outdoor_scenes",
    "large_omnivores_and_herbivores", "medium_mammals",
    "non-insect_invertebrates", "people", "reptiles", "small_mammals",
    "trees", "vehicles_1", "vehicles_2",
]

pytorch_transforms = Compose([ToTensor(), Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])


def apply_transforms(batch, label_column: str = "label"):
    """Apply transforms to the partition from FederatedDataset."""
    batch["img"] = [pytorch_transforms(img) for img in batch["img"]]
    if label_column != "label":
        batch["label"] = batch[label_column]
    return batch


def get_num_classes(dataset_name: str = "cifar10") -> int:
    """Return the number of classes for a supported dataset."""
    try:
        return DATASETS[dataset_name]["num_classes"]
    except KeyError as exc:
        raise ValueError(f"dataset must be one of {', '.join(DATASETS)}, got {dataset_name!r}") from exc


def load_data(
    partition_id: int,
    num_partitions: int,
    batch_size: int,
    data_partition: str = "iid",
    dataset_name: str = "cifar10",
):
    """Load a partition from a supported CIFAR dataset."""
    # Cache separately so changing the run configuration cannot reuse another split.
    global fds
    if dataset_name not in DATASETS:
        get_num_classes(dataset_name)
    dataset_config = DATASETS[dataset_name]
    cache_key = (dataset_name, num_partitions, data_partition)
    if cache_key not in fds:
        if data_partition == "iid":
            partitioner = IidPartitioner(num_partitions=num_partitions)
        elif data_partition in {"dirichlet-0.1", "dirichlet-0.5", "dirichlet-1.0"}:
            alpha = {
                "dirichlet-0.1": 0.1,
                "dirichlet-0.5": 0.5,
                "dirichlet-1.0": 1.0,
            }[data_partition]
            partitioner = DirichletPartitioner(
                num_partitions=num_partitions,
                partition_by="label",
                alpha=alpha,
                seed=42,
            )
        else:
            raise ValueError(
                "data_partition must be 'iid', 'dirichlet-0.1', "
                "'dirichlet-0.5', or 'dirichlet-1.0', "
                f"got {data_partition!r}"
            )
        fds[cache_key] = FederatedDataset(
            dataset=dataset_config["hub_id"],
            partitioners={"train": partitioner},
        )
    partition = fds[cache_key].load_partition(partition_id)
    # Divide data on each node: 80% train, 20% test
    partition_train_test = partition.train_test_split(test_size=0.2, seed=42)
    # Construct dataloaders
    label_column = dataset_config["label_column"]
    partition_train_test = partition_train_test.with_transform(
        lambda batch: apply_transforms(batch, label_column)
    )
    trainloader = DataLoader(
        partition_train_test["train"], batch_size=batch_size, shuffle=True
    )
    testloader = DataLoader(partition_train_test["test"], batch_size=batch_size)
    return trainloader, testloader


def load_centralized_dataset(dataset_name: str = "cifar10"):
    """Load the centralized test set for a supported CIFAR dataset."""
    if dataset_name not in DATASETS:
        get_num_classes(dataset_name)
    dataset_config = DATASETS[dataset_name]
    # Load entire test set
    test_dataset = load_dataset(dataset_config["hub_id"], split="test")
    label_column = dataset_config["label_column"]
    dataset = test_dataset.with_format("torch").with_transform(
        lambda batch: apply_transforms(batch, label_column)
    )
    return DataLoader(dataset, batch_size=128)


def train(net, trainloader, epochs, lr, device):
    """Train the model on the training set."""
    net.to(device)  # move model to GPU if available
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    net.train()
    running_loss = 0.0
    for _ in range(epochs):
        for batch in trainloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            loss = criterion(net(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
    avg_trainloss = running_loss / (epochs * len(trainloader))
    return avg_trainloss


def test(net, testloader, device, collect_superclass_metrics: bool = False):
    """Validate the model, optionally returning CIFAR-100 superclass accuracy."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    superclass_correct = torch.zeros(20, dtype=torch.long)
    superclass_total = torch.zeros(20, dtype=torch.long)
    with torch.no_grad():
        for batch in testloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            outputs = net(images)
            predictions = torch.max(outputs.data, 1)[1]
            loss += criterion(outputs, labels).item()
            is_correct = predictions == labels
            correct += is_correct.sum().item()
            if collect_superclass_metrics:
                if "coarse_label" not in batch:
Inc                    raise ValueError("Superclass metrics require CIFAR-100 coarse_label values")
                coarse_labels = batch["coarse_label"].long().cpu()
                correct_cpu = is_correct.cpu()
                for superclass_id in range(20):
                    in_superclass = coarse_labels == superclass_id
                    superclass_total[superclass_id] += in_superclass.sum()
                    superclass_correct[superclass_id] += (correct_cpu & in_superclass).sum()
    accuracy = correct / len(testloader.dataset)
    loss = loss / len(testloader)
    if collect_superclass_metrics:
        superclass_accuracy = {
            superclass_id: superclass_correct[superclass_id].item()
            / superclass_total[superclass_id].item()
            for superclass_id in range(20)
        }
        return loss, accuracy, superclass_accuracy
    return loss, accuracy

