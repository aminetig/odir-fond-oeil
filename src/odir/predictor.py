"""Prédiction en production avec le modèle exporté en ONNX (ONNX Runtime, sans PyTorch).

Deux décisions sont rendues pour chaque fond d'œil :
- `refer` : faut-il orienter le patient vers un ophtalmologue ? Le score est la probabilité
  que l'œil ne soit pas normal (1 - P(Normal)), et le seuil est choisi sur la validation pour
  détecter 95 % des yeux malades.
- `alerts` : quelles pathologies dépassent leur seuil. Chaque seuil est réglé sur la validation
  pour garder le rappel de la décision « classe la plus probable » avec moins de faux positifs
  (voir odir.evaluate).
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .labels import NAMES_FR
from .preprocess import preprocess


@dataclass
class Alert:
    code: str
    name: str
    probability: float
    threshold: float


@dataclass
class Prediction:
    label: str
    name: str
    confidence: float
    refer: bool
    abnormal_score: float
    alerts: list[Alert] = field(default_factory=list)
    probabilities: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class Predictor:
    def __init__(self, model_dir: str | Path, threads: int | None = None):
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "model_meta.json").read_text(encoding="utf-8"))
        self.classes: list[str] = self.meta["classes"]
        self.size: int = self.meta["img_size"]
        self.thresholds: dict[str, float] = self.meta.get("thresholds") or {}
        self.screening_threshold: float | None = self.meta.get("screening_threshold")

        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_dir / self.meta["onnx_file"]), options,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def proba_from_input(self, x: np.ndarray) -> np.ndarray:
        """x : float32 (n, 3, H, W) déjà normalisé -> probabilités (n, 8)."""
        logits = self.session.run(None, {self.input_name: x})[0]
        logits = logits - logits.max(axis=1, keepdims=True)  # softmax numériquement stable
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict_proba(self, image) -> np.ndarray:
        x = preprocess(image, self.size, self.meta["mean"], self.meta["std"])
        return self.proba_from_input(x)[0]

    def decide(self, proba: np.ndarray) -> Prediction:
        best = int(proba.argmax())
        label = self.classes[best]
        abnormal = 1.0 - float(proba[self.classes.index("N")])
        if self.screening_threshold is not None:
            refer = abnormal >= self.screening_threshold
        else:  # modèle pas encore évalué : simple décision « classe la plus probable »
            refer = label != "N"
        alerts = [
            Alert(code, NAMES_FR[code], round(float(proba[i]), 4), round(t, 4))
            for i, code in enumerate(self.classes)
            if (t := self.thresholds.get(code)) is not None and proba[i] >= t
        ]
        alerts.sort(key=lambda a: -a.probability)
        return Prediction(
            label=label,
            name=NAMES_FR[label],
            confidence=round(float(proba[best]), 4),
            refer=bool(refer),
            abnormal_score=round(abnormal, 4),
            alerts=alerts,
            probabilities={c: round(float(p), 4) for c, p in zip(self.classes, proba)},
        )

    def predict(self, image) -> Prediction:
        return self.decide(self.predict_proba(image))
