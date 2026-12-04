"""Les deux réseaux entraînés sur Colab, reconstruits en PyTorch pour l'export et Grad-CAM.

Le code d'entraînement est dans colab/train_odir.ipynb ; l'architecture doit rester identique.
"""

import json
import os
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

ROOT = Path(__file__).resolve().parents[2]
COLAB_DIR = Path(os.environ.get("ODIR_COLAB_DIR", ROOT / "models" / "colab"))
ARCHS = ["efficientnet_b3", "resnet50"]


def build(arch: str, num_classes: int = 8) -> nn.Module:
    if arch == "efficientnet_b3":
        model = models.efficientnet_b3(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"architecture inconnue : {arch}")
    return model


def last_conv_block(model: nn.Module, arch: str) -> nn.Module:
    """Dernier bloc convolutif : la couche que regarde Grad-CAM (10x10 en 300x300)."""
    return model.features[-1] if arch == "efficientnet_b3" else model.layer4[-1]


def served_arch(colab_dir: Path = COLAB_DIR) -> str:
    return json.loads((colab_dir / "served.json").read_text())["arch"]


def load_meta(arch: str, colab_dir: Path = COLAB_DIR) -> dict:
    return json.loads((colab_dir / f"meta_{arch}.json").read_text())


def load_model(arch: str, colab_dir: Path = COLAB_DIR) -> nn.Module:
    meta = load_meta(arch, colab_dir)
    model = build(arch, len(meta["classes"]))
    state = torch.load(colab_dir / f"{arch}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()
