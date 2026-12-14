"""Grad-CAM : où le modèle regarde pour prendre sa décision.

Fonctionne avec tout modèle exposant forward_features / forward_head
(modèles timm et SimpleCNN du projet). À appliquer APRÈS l'entraînement.
Précaution : Grad-CAM montre où le modèle regarde, pas que la prédiction est correcte.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


def gradcam(model, x: torch.Tensor, class_idx: int | None = None):
    """x : (1, 3, H, W). Retourne (carte (H, W) dans [0,1], indice de classe expliquée)."""
    model.eval()
    model.zero_grad(set_to_none=True)
    x = x.clone().requires_grad_(True)  # garantit un graphe même si le backbone est gelé
    with torch.enable_grad():
        feats = model.forward_features(x)
        feats.retain_grad()
        logits = model.forward_head(feats)
        idx = int(logits.argmax(1)) if class_idx is None else int(class_idx)
        logits[0, idx].backward()
    weights = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    model.zero_grad(set_to_none=True)
    return cam.detach().cpu().numpy(), idx


def denormalize(x: torch.Tensor, mean, std) -> np.ndarray:
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return (x.detach().cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


def overlay(image: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """image : (H, W, 3) float [0,1]. Retourne l'image avec la heatmap superposée."""
    heat = plt.get_cmap("jet")(cam)[..., :3]
    return np.clip((1 - alpha) * image + alpha * heat, 0, 1)


def save_gradcam_examples(model, dataset, indices, classes, mean, std, out_path, device,
                          titles: list[str] | None = None, cols: int = 4):
    """Grille : ligne du haut = images, ligne du bas = Grad-CAM de la classe prédite."""
    indices = list(indices)[: cols * 2]
    if not indices:
        return None
    rows = (len(indices) + cols - 1) // cols
    fig, axes = plt.subplots(rows * 2, cols, figsize=(3.2 * cols, 3.4 * rows * 2))
    axes = np.atleast_2d(axes)
    for ax in axes.flat:
        ax.axis("off")
    for n, i in enumerate(indices):
        x, y = dataset[i]
        cam, pred = gradcam(model, x.unsqueeze(0).to(device))
        img = denormalize(x, mean, std)
        r, c = divmod(n, cols)
        axes[2 * r, c].imshow(img)
        axes[2 * r, c].set_title(titles[n] if titles else f"vrai: {classes[y]}", fontsize=9)
        axes[2 * r + 1, c].imshow(overlay(img, cam))
        axes[2 * r + 1, c].set_title(f"Grad-CAM : {classes[pred]}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
