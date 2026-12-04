"""Grad-CAM : où le réseau regarde-t-il pour décider ?

Principe (Selvaraju et al., 2017). Le dernier bloc convolutif produit des cartes de 10x10 qui
gardent la position dans l'image. On calcule le gradient du score de la classe prédite par
rapport à ces cartes : sa moyenne dit l'importance de chaque carte pour cette classe. La somme
des cartes, pondérée par ces importances et passée dans un ReLU, donne une carte de chaleur que
l'on agrandit à la taille de l'image.

Contrôle chiffré : la part de la chaleur qui tombe sur la rétine plutôt que sur le fond noir
autour. Un réseau qui s'appuierait sur le cadre, le texte ou les bords de la photo (un « raccourci »)
se verrait ici.

Sorties : reports/gradcam_correct.png, reports/gradcam_errors.png, reports/gradcam.json
Lancer depuis la racine : python -m odir.gradcam
"""

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .labels import CLASSES, NAMES_FR
from .model import COLAB_DIR, ROOT, last_conv_block, load_meta, load_model, served_arch
from .preprocess import load_image, resize, to_input

REPORTS = ROOT / "reports"
IMAGES_DIR = ROOT / "data" / "images" / "preprocessed_images"
INK = "#191919"


class GradCAM:
    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model = model
        self._acts = self._grads = None
        layer.register_forward_hook(self._save_acts)

    def _save_acts(self, _module, _inp, out):
        self._acts = out
        out.register_hook(self._save_grads)

    def _save_grads(self, grad):
        self._grads = grad

    def __call__(self, x: torch.Tensor, cls: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Renvoie (carte de chaleur dans [0, 1] à la taille de x, probabilités)."""
        self.model.zero_grad(set_to_none=True)
        # Les poids sont gelés : c'est l'entrée qui porte le graphe des gradients
        logits = self.model(x.detach().clone().requires_grad_(True))
        probs = logits.softmax(1)[0].detach().numpy()
        cls = int(probs.argmax()) if cls is None else cls
        logits[0, cls].backward()
        weights = self._grads.mean(dim=(2, 3), keepdim=True)          # importance de chaque carte
        cam = F.relu((weights * self._acts).sum(1, keepdim=True))     # (1, 1, 10, 10)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().numpy()
        return cam / (cam.max() + 1e-8), probs


def retina_mask(pixels: np.ndarray) -> np.ndarray:
    """La rétine est le disque éclairé ; le fond autour est presque noir."""
    return pixels.mean(2) > 15


def overlay(ax, pixels, cam=None, title=None):
    ax.imshow(pixels)
    if cam is not None:
        ax.imshow(cam, cmap="jet", alpha=0.4, vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")


def main(per_class: int = 2, n_errors: int = 8) -> None:
    arch = served_arch()
    meta = load_meta(arch)
    model = load_model(arch)
    for p in model.parameters():
        p.requires_grad_(False)  # seul le gradient par rapport aux activations nous intéresse
    cam = GradCAM(model, last_conv_block(model, arch))

    probs = np.load(ROOT / "reports" / "probs_served.npz", allow_pickle=True)
    files, p_test = probs["test_files"], probs["test"]
    labels = pd.read_csv(ROOT / "data" / "splits.csv").set_index("filename")
    y = labels.loc[files, "label"].map(CLASSES.index).to_numpy()
    pred, conf = p_test.argmax(1), p_test.max(1)

    def run(i):
        pixels = resize(load_image(IMAGES_DIR / files[i]), meta["img_size"])
        x = torch.from_numpy(to_input(pixels, meta["mean"], meta["std"]))
        heat, pr = cam(x)
        return pixels, heat, pr

    # 1. Les prédictions justes les plus sûres, pour chaque classe
    fig, axes = plt.subplots(len(CLASSES), 2 * per_class, figsize=(4 * per_class * 1.6, 26))
    for r, c in enumerate(CLASSES):
        k = CLASSES.index(c)
        ok = np.where((y == k) & (pred == k))[0]
        chosen = ok[np.argsort(-conf[ok])][:per_class]
        for j in range(per_class):
            a_img, a_cam = axes[r, 2 * j], axes[r, 2 * j + 1]
            if j >= len(chosen):
                a_img.axis("off"); a_cam.axis("off")
                continue
            pixels, heat, pr = run(chosen[j])
            overlay(a_img, pixels, title=f"{NAMES_FR[c]}" if j == 0 else None)
            overlay(a_cam, pixels, heat, title=f"Grad-CAM · p = {pr[k]:.2f}")
    fig.suptitle("Grad-CAM : prédictions justes (test). Rouge = zones qui ont le plus pesé.",
                 color=INK, x=0.01, ha="left", y=0.995)
    fig.tight_layout()
    fig.savefig(REPORTS / "gradcam_correct.png", dpi=110)
    plt.close(fig)

    # 2. Les erreurs les plus sûres d'elles : celles qu'il faut comprendre
    wrong = np.where(pred != y)[0]
    worst = wrong[np.argsort(-conf[wrong])][:n_errors]
    cols = 4
    rows = math.ceil(len(worst) * 2 / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.5))
    axes = axes.ravel()
    for n, i in enumerate(worst):
        pixels, heat, pr = run(i)
        overlay(axes[2 * n], pixels, title=f"Vrai : {NAMES_FR[CLASSES[y[i]]]}")
        overlay(axes[2 * n + 1], pixels, heat,
                title=f"Prédit : {NAMES_FR[CLASSES[pred[i]]]} ({pr[pred[i]]:.2f})")
    for ax in axes[2 * len(worst):]:
        ax.axis("off")
    fig.suptitle("Grad-CAM : les erreurs les plus confiantes (test)", color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(REPORTS / "gradcam_errors.png", dpi=110)
    plt.close(fig)

    # 3. Contrôle sur tout le test : la chaleur tombe-t-elle sur la rétine ?
    inside, area = [], []
    for i in range(len(files)):
        pixels, heat, _ = run(i)
        mask = retina_mask(pixels)
        inside.append(float(heat[mask].sum() / (heat.sum() + 1e-8)))
        area.append(float(mask.mean()))
    report = {
        "arch": arch,
        "layer": "features[-1]" if arch == "efficientnet_b3" else "layer4[-1]",
        "test_images": len(files),
        "heat_on_retina_mean": float(np.mean(inside)),
        "heat_on_retina_p10": float(np.percentile(inside, 10)),
        "retina_area_share_mean": float(np.mean(area)),
        "images_with_less_than_half_heat_on_retina": int((np.array(inside) < 0.5).sum()),
    }
    (REPORTS / "gradcam.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
