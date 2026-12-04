"""Export du modèle retenu (sur la validation) en ONNX, avec vérification d'équivalence.

ONNX est un format standard de réseau de neurones. ONNX Runtime l'exécute sans PyTorch : l'image
Docker de l'API reste petite et démarre vite.

La vérification compare, sur 64 images de validation :
- PyTorch et ONNX sur le même processeur (doivent être identiques à ~1e-5 près) ;
- ONNX en local et les probabilités calculées sur le GPU de Colab (en float16, donc un
  petit écart est normal).

Lancer depuis la racine : python -m odir.export_onnx
"""

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import torch

from .model import COLAB_DIR, ROOT, load_meta, load_model, served_arch
from .predictor import Predictor
from .preprocess import preprocess

MODELS_DIR = ROOT / "models"
IMAGES_DIR = ROOT / "data" / "images" / "preprocessed_images"
ONNX_FILE = "odir.onnx"


def export(arch: str, out_dir: Path = MODELS_DIR, colab_dir: Path = COLAB_DIR) -> Path:
    meta = load_meta(arch, colab_dir)
    model = load_model(arch, colab_dir)
    size = meta["img_size"]
    dummy = torch.randn(1, 3, size, size)
    out = out_dir / ONNX_FILE
    torch.onnx.export(
        model, dummy, out, input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    old = out_dir / "model_meta.json"
    previous = json.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
    # L'empreinte des poids distingue deux entraînements faits le même jour
    digest = hashlib.sha256((colab_dir / f"{arch}.pt").read_bytes()).hexdigest()[:8]
    served = {
        "version": f"odir-{arch}-{date.today().isoformat()}-{digest}",
        "arch": arch,
        "onnx_file": ONNX_FILE,
        "classes": meta["classes"],
        "img_size": size,
        "mean": list(meta["mean"]),
        "std": list(meta["std"]),
        "best_epoch": meta["best_epoch"],
        "val_macro_auc": meta["val_macro_auc"],
        "thresholds": None,           # posés ensuite par odir.evaluate
        "screening_threshold": None,
    }
    if previous.get("version") == served["version"]:  # ré-export des mêmes poids
        served["thresholds"] = previous.get("thresholds")
        served["screening_threshold"] = previous.get("screening_threshold")
    old.write_text(json.dumps(served, indent=2), encoding="utf-8")
    return out


def check(arch: str, n: int = 64, colab_dir: Path = COLAB_DIR) -> dict:
    probs = np.load(colab_dir / f"probs_{arch}.npz", allow_pickle=True)
    files = probs["val_files"][:n]
    colab = probs["val"][:n]
    meta = load_meta(arch, colab_dir)
    x = np.concatenate([preprocess(IMAGES_DIR / f, meta["img_size"], meta["mean"], meta["std"])
                        for f in files])

    model = load_model(arch, colab_dir)
    with torch.no_grad():
        torch_p = torch.softmax(model(torch.from_numpy(x)), 1).numpy()
    predictor = Predictor(MODELS_DIR)
    onnx_p = np.concatenate([predictor.proba_from_input(x[i:i + 1]) for i in range(len(x))])
    return {
        "images": int(n),
        "onnx_vs_pytorch_max_abs_diff": float(np.abs(onnx_p - torch_p).max()),
        "onnx_vs_pytorch_same_class": float((onnx_p.argmax(1) == torch_p.argmax(1)).mean()),
        "onnx_vs_colab_gpu_max_abs_diff": float(np.abs(onnx_p - colab).max()),
        "onnx_vs_colab_gpu_same_class": float((onnx_p.argmax(1) == colab.argmax(1)).mean()),
    }


def main() -> None:
    arch = served_arch()
    path = export(arch)
    size_mb = path.stat().st_size / 2**20
    report = {"arch": arch, "onnx_size_mb": round(size_mb, 1), **check(arch)}
    print(json.dumps(report, indent=2))
    assert report["onnx_vs_pytorch_max_abs_diff"] < 1e-3, "ONNX et PyTorch divergent"
    assert report["onnx_vs_pytorch_same_class"] == 1.0
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "export.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Écrit : {path} ({size_mb:.0f} Mo) et models/model_meta.json")


if __name__ == "__main__":
    main()
