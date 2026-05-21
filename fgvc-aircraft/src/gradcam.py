import os
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image


class GradCAM:
    """Gradient-weighted Class Activation Mapping for any Conv-based model."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module = None):
        self.model      = model
        self.activations: torch.Tensor | None = None
        self.gradients:   torch.Tensor | None = None
        self._hooks: list = []

        layer = target_layer if target_layer is not None else self._last_conv(model)
        if layer is None:
            raise ValueError("Could not find a Conv2d layer — pass target_layer explicitly.")

        self._hooks.append(layer.register_forward_hook(self._fwd_hook))
        self._hooks.append(layer.register_full_backward_hook(self._bwd_hook))

    # ── hook callbacks ─────────────────────────────────────────────────────

    def _fwd_hook(self, module, input, output):
        self.activations = output.detach()

    def _bwd_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    # ── helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _last_conv(model: torch.nn.Module) -> torch.nn.Module | None:
        last = None
        for m in model.modules():
            if isinstance(m, torch.nn.Conv2d):
                last = m
        return last

    # ── main API ───────────────────────────────────────────────────────────

    def generate(self, input_tensor: torch.Tensor, class_idx: int = None):
        """Return (cam_normalized [H×W], predicted_class_idx)."""
        self.model.eval()
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = int(output.argmax(dim=1).item())

        self.model.zero_grad()
        output[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)   # [B, C, 1, 1]
        cam     = (weights * self.activations).sum(dim=1)          # [B, H, W]
        cam     = F.relu(cam).squeeze(0).cpu().numpy()             # [H, W]

        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()


# ── Visualisation helper ───────────────────────────────────────────────────

def visualize_gradcam(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    original_image,
    class_names: list[str],
    target_layer: torch.nn.Module = None,
    class_idx: int = None,
    save_path: str = None,
    device: torch.device = None,
):
    """
    Display original | heatmap | overlay for a single image.

    Args:
        image_tensor: shape [C, H, W], already normalised.
        original_image: PIL.Image or HxWx3 uint8 np.array (for display).
    Returns:
        (cam, predicted_class_idx)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    inp = image_tensor.unsqueeze(0).to(device)

    gcam = GradCAM(model, target_layer)
    cam, pred_idx = gcam.generate(inp, class_idx)
    gcam.remove_hooks()

    # Convert original_image to HxWx3 uint8
    if isinstance(original_image, Image.Image):
        img_np = np.array(original_image.convert("RGB"))
    else:
        img_np = np.asarray(original_image)
        if img_np.dtype != np.uint8:
            img_np = (img_np * 255).clip(0, 255).astype(np.uint8)

    h, w = img_np.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap     = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap     = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay     = np.uint8(0.5 * img_np + 0.5 * heatmap)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img_np);    axes[0].set_title("Original");             axes[0].axis("off")
    axes[1].imshow(cam_resized, cmap="jet")
    axes[1].set_title("Grad-CAM");                                         axes[1].axis("off")
    axes[2].imshow(overlay);   axes[2].set_title(f"Overlay\n{class_names[pred_idx]}"); axes[2].axis("off")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()
    return cam, pred_idx
