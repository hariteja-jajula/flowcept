import torch
import torch.nn as nn
import torch.optim as optim
from flowcept import Flowcept
from flowcept.instrumentation.flowcept_task import flowcept_task
from flowcept.instrumentation.flowcept_torch import (
    flowcept_torch,
    FlowceptEpochLoop,
)


@flowcept_torch
class SingleLayerPerceptron(nn.Module):
    def __init__(self, input_size, **kwargs):
        kwargs.pop("get_profile", None)  # consume before passing to nn.Module
        super().__init__(**kwargs)
        self.layer = nn.Linear(input_size, 1)

    def forward(self, x):
        return torch.sigmoid(self.layer(x))


def get_dataset(n_samples, split_ratio):
    X = torch.cat(
        [torch.randn(n_samples // 2, 2) + 2, torch.randn(n_samples // 2, 2) - 2]
    )
    y = torch.cat(
        [torch.zeros(n_samples // 2), torch.ones(n_samples // 2)]
    ).unsqueeze(1)
    n_train = int(n_samples * split_ratio)
    X_train, X_val = X[:n_train], X[n_train:]
    y_train, y_val = y[:n_train], y[n_train:]
    return X_train, y_train, X_val, y_val


@flowcept_task
def main(n_samples, split_ratio, n_input_neurons, epochs, seed):
    torch.manual_seed(seed)
    X_train, y_train, X_val, y_val = get_dataset(n_samples, split_ratio)

    model = SingleLayerPerceptron(input_size=n_input_neurons, get_profile=True)
    criterion = nn.BCELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    epoch_loop = FlowceptEpochLoop(items=range(epochs), model=model)

    for epoch in epoch_loop:
        model.train()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            val_loss = criterion(val_outputs, y_val).item()
            predictions = val_outputs.round()
            val_accuracy = predictions.eq(y_val).sum().item() / y_val.size(0)

        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Train Loss: {loss.item():.4f}, "
            f"Val Loss: {val_loss:.4f}, "
            f"Val Accuracy: {val_accuracy:.2f}"
        )

    print(f"\nFinal Val Loss: {val_loss:.4f}, Final Val Accuracy: {val_accuracy:.2f}")
    return {"val_loss": val_loss, "val_accuracy": val_accuracy}


if __name__ == "__main__":
    params = dict(
        n_samples=200,
        split_ratio=0.8,
        n_input_neurons=2,
        epochs=10,
        seed=0,
    )

    with Flowcept(
        workflow_name="perceptron_train",
        workflow_args=params,
        check_safe_stops=False,
    ):
        result = main(**params)
        print(result)

