import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
from tqdm import tqdm


# ── Raw predictions ────────────────────────────────────────────────────────

def get_predictions(model, dataloader, device=None):
    """Return (preds, labels, probs) as numpy arrays."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    model.to(device)

    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Predicting"):
            inputs  = inputs.to(device)
            outputs = model(inputs)
            probs   = torch.softmax(outputs, dim=1)
            preds   = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    return np.array(all_preds), np.array(all_labels), np.array(all_probs)


# ── Metrics ────────────────────────────────────────────────────────────────

def compute_metrics(model, dataloader, classes, device=None) -> dict:
    """Compute top-1 accuracy, top-5 accuracy and weighted F1."""
    preds, labels, probs = get_predictions(model, dataloader, device)

    top1 = float(np.mean(preds == labels))

    top5_correct = sum(
        labels[i] in np.argsort(probs[i])[-5:]
        for i in range(len(labels))
    )
    top5 = top5_correct / len(labels)

    f1 = float(f1_score(labels, preds, average="weighted", zero_division=0))

    metrics = {"top1_accuracy": top1, "top5_accuracy": top5, "f1_weighted": f1}

    print(f"  Top-1 Accuracy : {top1:.4f}")
    print(f"  Top-5 Accuracy : {top5:.4f}")
    print(f"  F1 (weighted)  : {f1:.4f}")
    return metrics, preds, labels, probs


# ── Plots ──────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    labels, preds, classes,
    save_path: str = "outputs/figures/confusion_matrix.png",
    top_n: int = 20,
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    counts = np.bincount(labels, minlength=len(classes))
    top_idx = np.argsort(counts)[-top_n:]

    mask  = np.isin(labels, top_idx)
    l_sub = labels[mask]
    p_sub = preds[mask]

    sorted_idx   = sorted(top_idx)
    remap        = {old: new for new, old in enumerate(sorted_idx)}
    top_names    = [classes[i] for i in sorted_idx]

    l_mapped = np.array([remap[v] for v in l_sub])
    p_mapped = np.array([remap.get(v, -1) for v in p_sub])
    valid    = p_mapped >= 0
    cm       = confusion_matrix(l_mapped[valid], p_mapped[valid])

    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=top_names, yticklabels=top_names, ax=ax,
    )
    ax.set_title(f"Confusion Matrix — Top {top_n} Classes", fontsize=14)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix → {save_path}")


def plot_roc_curve(
    labels, probs, classes,
    save_path: str = "outputs/figures/roc_curve.png",
    top_n: int = 10,
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    num_classes = len(classes)

    counts    = np.bincount(labels, minlength=num_classes)
    top_idx   = np.argsort(counts)[-top_n:]
    labels_bin = label_binarize(labels, classes=list(range(num_classes)))

    plt.figure(figsize=(12, 8))
    for i in top_idx:
        fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
        roc_auc     = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=1.5, label=f"{classes[i]} (AUC={roc_auc:.2f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curves – Top {top_n} Classes (One-vs-Rest)")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved ROC curve → {save_path}")


def plot_learning_curves(
    history: dict,
    model_name: str = "model",
    save_dir: str = "outputs/figures",
):
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, history["train_loss"], "b-o", ms=4, label="Train")
    axes[0].plot(epochs, history["val_loss"],   "r-o", ms=4, label="Val")
    axes[0].set_title(f"{model_name} – Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], "b-o", ms=4, label="Train")
    axes[1].plot(epochs, history["val_acc"],   "r-o", ms=4, label="Val")
    axes[1].set_title(f"{model_name} – Accuracy")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.suptitle(model_name, fontsize=13)
    plt.tight_layout()
    out = os.path.join(save_dir, f"{model_name}_learning_curves.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved learning curves → {out}")


def compare_models(
    results_dict: dict,
    save_path: str = "outputs/results.csv",
) -> pd.DataFrame:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    rows = [
        {
            "Model":           name,
            "Top-1 Accuracy":  f"{m['top1_accuracy']:.4f}",
            "Top-5 Accuracy":  f"{m['top5_accuracy']:.4f}",
            "F1 (Weighted)":   f"{m['f1_weighted']:.4f}",
        }
        for name, m in results_dict.items()
    ]
    df = pd.DataFrame(rows)
    df.to_csv(save_path, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved comparison table → {save_path}")
    return df
