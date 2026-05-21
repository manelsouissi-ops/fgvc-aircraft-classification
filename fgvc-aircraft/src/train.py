import os
import copy
import torch
import torch.nn as nn
from tqdm import tqdm


def train_model(
    model: nn.Module,
    dataloaders: dict,
    optimizer: torch.optim.Optimizer,
    scheduler=None,
    num_epochs: int = 25,
    device: torch.device | None = None,
    checkpoint_dir: str = "outputs/checkpoints",
    model_name: str = "model",
    patience: int = 5,
) -> tuple[nn.Module, dict]:
    """Train a model with early stopping.

    Returns the best model (by val accuracy) and a history dict with per-epoch
    train_loss, val_loss, train_acc, val_acc lists.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(checkpoint_dir, exist_ok=True)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_wts   = copy.deepcopy(model.state_dict())
    best_val_acc     = 0.0
    patience_counter = 0

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}  {'─' * 40}")

        for phase in ("train", "val"):
            model.train() if phase == "train" else model.eval()

            running_loss     = 0.0
            running_corrects = 0

            pbar = tqdm(dataloaders[phase], desc=f"  {phase:5s}", leave=False)
            for inputs, labels in pbar:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss     = criterion(outputs, labels)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss     += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels)
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            n          = len(dataloaders[phase].dataset)
            epoch_loss = running_loss / n
            epoch_acc  = running_corrects.double().item() / n

            print(f"  {phase.capitalize():5s} │ loss {epoch_loss:.4f}  acc {epoch_acc:.4f}")

            if phase == "train":
                history["train_loss"].append(epoch_loss)
                history["train_acc"].append(epoch_acc)
            else:
                history["val_loss"].append(epoch_loss)
                history["val_acc"].append(epoch_acc)

                if epoch_acc > best_val_acc:
                    best_val_acc     = epoch_acc
                    best_wts         = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                    torch.save(
                        {
                            "epoch":               epoch + 1,
                            "model_state_dict":    model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "val_acc":             best_val_acc,
                        },
                        os.path.join(checkpoint_dir, f"{model_name}_best.pth"),
                    )
                    print(f"  ✔  New best saved  (val_acc={best_val_acc:.4f})")
                else:
                    patience_counter += 1
                    print(f"  patience {patience_counter}/{patience}")

        if scheduler is not None:
            scheduler.step()

        if patience_counter >= patience:
            print(f"\nEarly stopping after epoch {epoch + 1}.")
            break

    print(f"\nTraining complete. Best val acc: {best_val_acc:.4f}")
    model.load_state_dict(best_wts)
    return model, history
