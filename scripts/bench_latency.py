"""Temps de prédiction par image, en direct (ONNX Runtime) ou à travers l'API.

    python scripts/bench_latency.py                                   # en direct
    python scripts/bench_latency.py --url http://localhost:8000 --label docker

Une image à la fois, comme en production : c'est la latence vue par l'utilisateur, pas un
débit par lots. Résultat ajouté à reports/latency.json.
"""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from odir.predictor import Predictor  # noqa: E402
from odir.preprocess import preprocess  # noqa: E402

IMAGES = ROOT / "data" / "images" / "preprocessed_images"


def stats(ms: list[float]) -> dict:
    ms = sorted(ms)
    return {"p50_ms": round(statistics.median(ms), 1),
            "p95_ms": round(ms[int(0.95 * (len(ms) - 1))], 1),
            "mean_ms": round(statistics.fmean(ms), 1), "n": len(ms)}


def cpu_name() -> str:
    if platform.system() == "Windows":
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def direct(files: list[Path], warmup: int) -> dict:
    predictor = Predictor(ROOT / "models")
    meta = predictor.meta
    pre, inf, total = [], [], []
    for i, f in enumerate(files):
        data = f.read_bytes()  # lecture disque hors mesure : l'API reçoit déjà les octets
        t0 = time.perf_counter()
        x = preprocess(data, meta["img_size"], meta["mean"], meta["std"])
        t1 = time.perf_counter()
        predictor.decide(predictor.proba_from_input(x)[0])
        t2 = time.perf_counter()
        if i >= warmup:
            pre.append((t1 - t0) * 1000)
            inf.append((t2 - t1) * 1000)
            total.append((t2 - t0) * 1000)
    return {"model_version": meta["version"], "preprocess": stats(pre),
            "inference": stats(inf), "total": stats(total)}


def http(files: list[Path], warmup: int, url: str) -> dict:
    import httpx
    total, server = [], []
    with httpx.Client(base_url=url, timeout=30) as client:
        client.get("/health").raise_for_status()
        for i, f in enumerate(files):
            t0 = time.perf_counter()
            r = client.post("/predict", files={"file": (f.name, f.read_bytes(), "image/jpeg")})
            r.raise_for_status()
            if i >= warmup:
                total.append((time.perf_counter() - t0) * 1000)
                server.append(r.json()["latency_ms"])
    return {"url": url, "end_to_end": stats(total), "server_side": stats(server)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="mesurer à travers l'API (ex. http://localhost:8000)")
    ap.add_argument("--label", default=None, help="nom de la mesure dans latency.json")
    ap.add_argument("-n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()

    df = pd.read_csv(ROOT / "data" / "splits.csv")
    names = df.loc[df.split == "test", "filename"].head(args.n + args.warmup)
    files = [IMAGES / f for f in names]

    result = http(files, args.warmup, args.url) if args.url else direct(files, args.warmup)
    result["machine"] = {"cpu": cpu_name(), "logical_cores": os.cpu_count(),
                         "os": f"{platform.system()} {platform.release()}"}
    label = args.label or ("http" if args.url else "direct")
    out = ROOT / "reports" / "latency.json"
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    data[label] = result
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({label: result}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
