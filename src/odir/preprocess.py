"""Prétraitement d'une image, partagé par l'évaluation, l'API et les tests.

Uniquement Pillow et NumPy : l'image Docker de l'API n'embarque pas PyTorch. Le redimensionnement
est exactement celui de l'entraînement (Pillow, bilinéaire, voir colab/train_odir.ipynb), pour
qu'une même photo reçoive le même score à l'entraînement et en production.
"""

import io
from pathlib import Path

import numpy as np
from PIL import Image

from .labels import IMG_SIZE, MEAN, STD


def load_image(source: str | Path | bytes | Image.Image) -> Image.Image:
    if isinstance(source, Image.Image):
        image = source
    elif isinstance(source, bytes):
        image = Image.open(io.BytesIO(source))
    else:
        image = Image.open(source)
    image.load()  # lève une erreur maintenant si le fichier est tronqué ou n'est pas une image
    return image.convert("RGB")


def resize(image: Image.Image, size: int = IMG_SIZE) -> np.ndarray:
    """Image RGB redimensionnée, en uint8 de forme (size, size, 3)."""
    return np.asarray(image.resize((size, size), Image.BILINEAR))


def to_input(pixels: np.ndarray, mean=MEAN, std=STD) -> np.ndarray:
    """uint8 (H, W, 3) -> float32 (1, 3, H, W), normalisé comme pour ImageNet."""
    x = pixels.astype(np.float32) / 255.0
    x = (x - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def preprocess(source, size: int = IMG_SIZE, mean=MEAN, std=STD) -> np.ndarray:
    return to_input(resize(load_image(source), size), mean, std)
