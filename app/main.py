"""API de dépistage des maladies oculaires sur fond d'œil.

- POST /predict   une photo de fond d'œil : orienter ou non vers un ophtalmologue, pathologies
                  suspectées, probabilités des 8 classes, temps de calcul
- GET  /health    état du service (Docker, supervision)
- GET  /model     informations sur le modèle servi
- GET  /          page de démonstration
- GET  /docs      documentation interactive générée par FastAPI

Lancer : uvicorn app.main:app --port 8000

Outil de démonstration, pas un dispositif médical : il n'est ni validé cliniquement, ni marqué CE.
"""

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import UnidentifiedImageError
from pydantic import BaseModel, Field

from odir.predictor import Predictor

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "models"))
STATIC = Path(__file__).resolve().parent / "static"
MAX_BYTES = 10 * 2**20
log = logging.getLogger("odir")


class AlertOut(BaseModel):
    code: str
    name: str
    probability: float
    threshold: float


class PredictOut(BaseModel):
    refer: bool = Field(description="Vrai : orienter le patient vers un ophtalmologue")
    abnormal_score: float = Field(description="1 - P(Normal), de 0 à 1")
    label: str = Field(description="Classe la plus probable (code ODIR)")
    name: str
    confidence: float
    alerts: list[AlertOut] = Field(description="Pathologies au-dessus de leur seuil")
    probabilities: dict[str, float]
    latency_ms: float = Field(description="Prétraitement et inférence, hors réseau")
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Le modèle est chargé une seule fois, au démarrage, et partagé par toutes les requêtes
    app.state.predictor = Predictor(MODEL_DIR)
    log.info("modèle chargé : %s", app.state.predictor.meta["version"])
    yield


app = FastAPI(title="ODIR : dépistage sur fond d'œil", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "model_version": request.app.state.predictor.meta["version"]}


@app.get("/model")
def model_info(request: Request) -> dict:
    meta = request.app.state.predictor.meta
    keys = ["version", "arch", "classes", "img_size", "best_epoch", "val_macro_auc",
            "thresholds", "screening_threshold"]
    return {k: meta.get(k) for k in keys}


@app.post("/predict", response_model=PredictOut)
async def predict(request: Request, file: UploadFile = File(...)) -> PredictOut:
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image trop lourde (10 Mo au plus)")
    predictor: Predictor = request.app.state.predictor
    start = time.perf_counter()
    try:
        prediction = predictor.predict(data)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(400, "Fichier illisible : envoyez une image JPEG ou PNG") from exc
    latency = (time.perf_counter() - start) * 1000
    return PredictOut(**prediction.to_dict(), latency_ms=round(latency, 1),
                      model_version=predictor.meta["version"])


@app.get("/", include_in_schema=False)
def demo() -> FileResponse:
    return FileResponse(STATIC / "index.html")
