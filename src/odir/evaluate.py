"""Évaluation finale sur le jeu de test, avec le modèle servi (ONNX).

Tout ce qui est réglé (choix du modèle, seuils) l'est sur la VALIDATION ; le test ne sert qu'à
mesurer, une fois. Sorties :
- reports/evaluation.json et reports/RESULTS.md : tous les chiffres ;
- reports/confusion_matrix.png, roc_curves.png, false_positives.png ;
- models/model_meta.json : les seuils, lus par l'API.

Trois mesures :
1. AUC et F1 par pathologie, matrice de confusion, intervalles de confiance à 95 % (bootstrap
   par patient : les deux yeux d'un patient sont tirés ensemble).
2. Faux positifs avant / après optimisation des seuils. Avant : on annonce la classe la plus
   probable (argmax). Après : pour chaque pathologie, le seuil le plus haut qui garde, sur la
   validation, au moins le rappel de l'argmax. Même nombre de malades détectés, moins de
   fausses alertes. Le gain est mesuré sur le test, avec le rappel obtenu.
3. Dépistage : orienter ou non vers un ophtalmologue, au seuil qui détecte 95 % des yeux
   malades sur la validation.

Lancer depuis la racine : python -m odir.evaluate
"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score,
                             roc_curve)

from .labels import CLASSES, NAMES_FR, PATHOLOGIES
from .model import ARCHS, COLAB_DIR, ROOT
from .predictor import Predictor
from .preprocess import preprocess

REPORTS = ROOT / "reports"
MODELS_DIR = ROOT / "models"
IMAGES_DIR = ROOT / "data" / "images" / "preprocessed_images"
SPLITS = ROOT / "data" / "splits.csv"
SCREENING_SENSITIVITY = 0.95
N_BOOT = 1000
SEED = 42

# Couleurs (palette de référence du guide dataviz) : bleu = avant, orange = après
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


# --------------------------------------------------------------------------- probabilités

def served_probs(predictor: Predictor, files: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Probabilités du modèle ONNX servi, une image à la fois, comme dans l'API (avec cache)."""
    cache = REPORTS / "probs_served.npz"
    if cache.exists():
        cached = np.load(cache, allow_pickle=True)
        if (cached.get("version") == predictor.meta["version"]
                and all(np.array_equal(cached[f"{s}_files"], f) for s, f in files.items())):
            return {s: cached[s] for s in files}
    out = {}
    for split, names in files.items():
        print(f"  prédiction ONNX : {len(names)} images ({split})...")
        x = (preprocess(IMAGES_DIR / f, predictor.size, predictor.meta["mean"],
                        predictor.meta["std"]) for f in names)
        out[split] = np.stack([predictor.proba_from_input(xi)[0] for xi in x])
    np.savez(cache, version=predictor.meta["version"],
             **out, **{f"{s}_files": f for s, f in files.items()})
    return out


# --------------------------------------------------------------------------- métriques

def summary(y: np.ndarray, p: np.ndarray) -> dict:
    pred = p.argmax(1)
    return {
        "macro_auc": float(roc_auc_score(y, p, multi_class="ovr", average="macro",
                                         labels=range(len(CLASSES)))),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }


def per_class(y: np.ndarray, p: np.ndarray) -> dict:
    prec, rec, f1, support = precision_recall_fscore_support(
        y, p.argmax(1), labels=range(len(CLASSES)), zero_division=0)
    return {
        c: {"auc": float(roc_auc_score(y == k, p[:, k])), "f1": float(f1[k]),
            "precision": float(prec[k]), "recall": float(rec[k]), "support": int(support[k])}
        for k, c in enumerate(CLASSES)
    }


def bootstrap(y: np.ndarray, p: np.ndarray, groups: np.ndarray, n: int = N_BOOT) -> dict:
    """IC à 95 % en tirant des PATIENTS avec remise (leurs deux yeux ensemble)."""
    rng = np.random.default_rng(SEED)
    patients = np.unique(groups)
    rows = {g: np.where(groups == g)[0] for g in patients}
    stats = {"macro_auc": [], "macro_f1": []}
    for _ in range(n):
        idx = np.concatenate([rows[g] for g in rng.choice(patients, len(patients))])
        if len(np.unique(y[idx])) < len(CLASSES):
            continue
        s = summary(y[idx], p[idx])
        stats["macro_auc"].append(s["macro_auc"])
        stats["macro_f1"].append(s["macro_f1"])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in stats.items()}


def threshold_for_recall(scores_pos: np.ndarray, recall: float) -> float:
    """Le seuil le plus haut qui garde au moins `recall` des positifs (score >= seuil).

    Un rappel visé de 0 donne le seuil 1.0 : la classe n'est jamais signalée, comme avec l'argmax.
    """
    m = math.ceil(recall * len(scores_pos) - 1e-9)
    if m == 0:
        return 1.0
    return float(np.sort(scores_pos)[::-1][m - 1])


def tune_thresholds(y_val: np.ndarray, p_val: np.ndarray) -> dict[str, float]:
    thresholds = {}
    pred = p_val.argmax(1)
    for c in PATHOLOGIES:
        k = CLASSES.index(c)
        pos = y_val == k
        argmax_recall = float((pred[pos] == k).mean())
        thresholds[c] = threshold_for_recall(p_val[pos, k], argmax_recall)
    return thresholds


def false_positives(y: np.ndarray, p: np.ndarray, thresholds: dict[str, float]) -> dict:
    rows, pred = {}, p.argmax(1)
    for c in PATHOLOGIES:
        k = CLASSES.index(c)
        pos = y == k
        before = pred == k
        after = p[:, k] >= thresholds[c]
        rows[c] = {
            "threshold": thresholds[c],
            "fp_before": int((before & ~pos).sum()), "fp_after": int((after & ~pos).sum()),
            "tp_before": int((before & pos).sum()), "tp_after": int((after & pos).sum()),
            "positives": int(pos.sum()),
        }
    total = {key: sum(r[key] for r in rows.values())
             for key in ["fp_before", "fp_after", "tp_before", "tp_after", "positives"]}
    total["fp_reduction"] = 1 - total["fp_after"] / total["fp_before"]
    total["recall_before"] = total["tp_before"] / total["positives"]
    total["recall_after"] = total["tp_after"] / total["positives"]
    return {"per_pathology": rows, "total": total}


def screening(y_val, p_val, y_test, p_test, sensitivity=SCREENING_SENSITIVITY) -> dict:
    n = CLASSES.index("N")
    sick_val, sick_test = y_val != n, y_test != n
    score_val, score_test = 1 - p_val[:, n], 1 - p_test[:, n]
    t = threshold_for_recall(score_val[sick_val], sensitivity)
    refer = score_test >= t
    argmax_refer = p_test.argmax(1) != n
    return {
        "threshold": t,
        "target_sensitivity_on_val": sensitivity,
        "auc": float(roc_auc_score(sick_test, score_test)),
        "sensitivity": float(refer[sick_test].mean()),
        "specificity": float((~refer[~sick_test]).mean()),
        "share_not_referred": float((~refer).mean()),
        "argmax_sensitivity": float(argmax_refer[sick_test].mean()),
        "argmax_specificity": float((~argmax_refer[~sick_test]).mean()),
    }


# --------------------------------------------------------------------------- figures

def _style(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def plot_confusion(y, p, path: Path):
    cm = confusion_matrix(y, p.argmax(1), labels=range(len(CLASSES)))
    pct = cm / cm.sum(1, keepdims=True)
    names = [NAMES_FR[c] for c in CLASSES]
    fig, ax = plt.subplots(figsize=(9.5, 8))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j]:
                ax.text(j, i, f"{pct[i, j]:.0%}\n{cm[i, j]}", ha="center", va="center",
                        fontsize=8.5, color="white" if pct[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(CLASSES)), names, rotation=35, ha="right")
    ax.set_yticks(range(len(CLASSES)), names)
    ax.set_xlabel("Classe prédite", color=INK)
    ax.set_ylabel("Vraie classe", color=INK)
    ax.set_title("Matrice de confusion, jeu de test (% de chaque vraie classe, et nombre)",
                 color=INK, loc="left")
    ax.tick_params(length=0, labelcolor=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(y, p, path: Path):
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharex=True, sharey=True)
    for k, (c, ax) in enumerate(zip(CLASSES, axes.ravel())):
        fpr, tpr, _ = roc_curve(y == k, p[:, k])
        auc = roc_auc_score(y == k, p[:, k])
        ax.plot([0, 1], [0, 1], color=GRID, lw=1)
        ax.plot(fpr, tpr, color=BLUE, lw=2)
        ax.set_title(f"{NAMES_FR[c]}\nAUC {auc:.3f} · {int((y == k).sum())} images",
                     fontsize=10, color=INK, loc="left")
        ax.set_aspect("equal")
        _style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Taux de faux positifs", color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("Rappel", color=INK)
    fig.suptitle("Courbes ROC par classe (une classe contre toutes), jeu de test",
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_false_positives(fp: dict, path: Path):
    rows = fp["per_pathology"]
    codes = sorted(rows, key=lambda c: rows[c]["fp_before"])
    yy = np.arange(len(codes))
    h = 0.38
    fig, ax = plt.subplots(figsize=(9, 5.5))
    before = [rows[c]["fp_before"] for c in codes]
    after = [rows[c]["fp_after"] for c in codes]
    ax.barh(yy + h / 2 + 0.01, before, h, color=BLUE, label="Avant : classe la plus probable")
    ax.barh(yy - h / 2 - 0.01, after, h, color=ORANGE, label="Après : seuils optimisés")
    for i, c in enumerate(codes):
        ax.text(before[i] + 0.5, i + h / 2, str(before[i]), va="center", fontsize=8.5, color=INK)
        ax.text(after[i] + 0.5, i - h / 2, str(after[i]), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(yy, [NAMES_FR[c] for c in codes])
    ax.set_xlabel("Faux positifs sur le jeu de test", color=INK)
    t = fp["total"]
    ax.set_title(f"Faux positifs : {t['fp_before']} → {t['fp_after']} "
                 f"({-t['fp_reduction']:+.0%}), rappel {t['recall_before']:.1%} → "
                 f"{t['recall_after']:.1%}", color=INK, loc="left", pad=30)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
              borderaxespad=0.2)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- rapport

def write_markdown(ev: dict, path: Path):
    s, ci = ev["test"]["summary"], ev["test"]["ci95"]
    lines = [
        "# Résultats ODIR (jeu de test)",
        "",
        f"Modèle servi : **{ev['arch']}** (ONNX), choisi sur la validation. "
        f"Test : {ev['test']['images']} images de {ev['test']['patients']} patients, "
        "aucun vu à l'entraînement ou à la validation.",
        "",
        "## Vue d'ensemble",
        "",
        "| Mesure | Test | IC 95 % (bootstrap par patient) |",
        "| --- | --- | --- |",
        f"| AUC macro | {s['macro_auc']:.3f} | {ci['macro_auc'][0]:.3f} – {ci['macro_auc'][1]:.3f} |",
        f"| F1 macro | {s['macro_f1']:.3f} | {ci['macro_f1'][0]:.3f} – {ci['macro_f1'][1]:.3f} |",
        f"| Justesse | {s['accuracy']:.3f} | |",
        f"| Justesse équilibrée | {s['balanced_accuracy']:.3f} | |",
        "",
        "## Par classe",
        "",
        "| Classe | AUC | F1 | Précision | Rappel | Images |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for c, m in ev["test"]["per_class"].items():
        lines.append(f"| {NAMES_FR[c]} | {m['auc']:.3f} | {m['f1']:.3f} | {m['precision']:.3f} "
                     f"| {m['recall']:.3f} | {m['support']} |")
    fp = ev["false_positives"]
    t = fp["total"]
    lines += [
        "",
        "## Faux positifs avant et après optimisation des seuils",
        "",
        "Seuils réglés sur la validation (même rappel que l'argmax), mesurés sur le test.",
        "",
        "| Pathologie | Seuil | FP avant | FP après | Détectés avant | Détectés après | Malades |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c, r in fp["per_pathology"].items():
        lines.append(f"| {NAMES_FR[c]} | {r['threshold']:.3f} | {r['fp_before']} | "
                     f"{r['fp_after']} | {r['tp_before']} | {r['tp_after']} | {r['positives']} |")
    lines += [
        f"| **Total** | | **{t['fp_before']}** | **{t['fp_after']}** | **{t['tp_before']}** | "
        f"**{t['tp_after']}** | **{t['positives']}** |",
        "",
        f"**Faux positifs : {-t['fp_reduction']:+.1%}**, rappel {t['recall_before']:.1%} → "
        f"{t['recall_after']:.1%}.",
    ]
    sc = ev["screening"]
    lines += [
        "",
        "## Dépistage : orienter vers un ophtalmologue ?",
        "",
        f"Score « œil anormal » = 1 − P(Normal). AUC {sc['auc']:.3f}. Seuil fixé sur la "
        f"validation pour détecter {sc['target_sensitivity_on_val']:.0%} des yeux malades.",
        "",
        "| Sur le test | Sensibilité | Spécificité |",
        "| --- | --- | --- |",
        f"| Seuil de dépistage | {sc['sensitivity']:.1%} | {sc['specificity']:.1%} |",
        f"| Classe la plus probable | {sc['argmax_sensitivity']:.1%} | "
        f"{sc['argmax_specificity']:.1%} |",
        "",
        f"Au seuil de dépistage, {sc['share_not_referred']:.1%} des yeux du test ne sont pas "
        "orientés vers le spécialiste.",
    ]
    if ev.get("comparison"):
        lines += ["", "## Comparaison des architectures", "",
                  "| Modèle | AUC macro val | F1 macro val | AUC macro test | F1 macro test |",
                  "| --- | --- | --- | --- | --- |"]
        for arch, m in ev["comparison"].items():
            lines.append(f"| {arch} | {m['val']['macro_auc']:.3f} | {m['val']['macro_f1']:.3f} "
                         f"| {m['test']['macro_auc']:.3f} | {m['test']['macro_f1']:.3f} |")
    if ev.get("consistency"):
        c = ev["consistency"]
        lines += ["", f"Contrôle : ONNX en local et PyTorch sur le GPU de Colab donnent la même "
                      f"classe pour {c['same_class']:.2%} des images de test (écart de "
                      f"probabilité maximal {c['max_abs_diff']:.4f})."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    df = pd.read_csv(SPLITS)
    predictor = Predictor(MODELS_DIR)
    arch = predictor.meta["arch"]
    colab = np.load(COLAB_DIR / f"probs_{arch}.npz", allow_pickle=True)
    files = {s: colab[f"{s}_files"] for s in ["val", "test"]}
    for s in files:
        assert set(files[s]) == set(df.loc[df.split == s, "filename"]), f"{s} ≠ splits.csv"

    probs = served_probs(predictor, files)
    info = df.set_index("filename")
    y = {s: info.loc[files[s], "label"].map(CLASSES.index).to_numpy() for s in files}
    groups = info.loc[files["test"], "patient_id"].to_numpy()

    thresholds = tune_thresholds(y["val"], probs["val"])
    ev = {
        "arch": arch,
        "model_version": predictor.meta["version"],
        "val": {"summary": summary(y["val"], probs["val"])},
        "test": {
            "images": int(len(y["test"])),
            "patients": int(len(np.unique(groups))),
            "summary": summary(y["test"], probs["test"]),
            "per_class": per_class(y["test"], probs["test"]),
            "ci95": bootstrap(y["test"], probs["test"], groups),
            "confusion_matrix": confusion_matrix(y["test"], probs["test"].argmax(1),
                                                 labels=range(len(CLASSES))).tolist(),
        },
        "false_positives": false_positives(y["test"], probs["test"], thresholds),
        "false_positives_on_val": false_positives(y["val"], probs["val"], thresholds)["total"],
        "screening": screening(y["val"], probs["val"], y["test"], probs["test"]),
        "consistency": {
            "same_class": float((probs["test"].argmax(1) == colab["test"].argmax(1)).mean()),
            "max_abs_diff": float(np.abs(probs["test"] - colab["test"]).max()),
        },
    }
    # Comparaison des deux architectures (probabilités calculées sur Colab)
    comparison = {}
    for a in ARCHS:
        f = COLAB_DIR / f"probs_{a}.npz"
        if f.exists():
            pa = np.load(f, allow_pickle=True)
            assert np.array_equal(pa["test_files"], files["test"])
            comparison[a] = {"val": summary(y["val"], pa["val"]),
                             "test": summary(y["test"], pa["test"])}
    ev["comparison"] = comparison

    (REPORTS / "evaluation.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
    write_markdown(ev, REPORTS / "RESULTS.md")
    plot_confusion(y["test"], probs["test"], REPORTS / "confusion_matrix.png")
    plot_roc(y["test"], probs["test"], REPORTS / "roc_curves.png")
    plot_false_positives(ev["false_positives"], REPORTS / "false_positives.png")

    meta_path = MODELS_DIR / "model_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["thresholds"] = {c: round(t, 6) for c, t in thresholds.items()}
    meta["screening_threshold"] = round(ev["screening"]["threshold"], 6)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print((REPORTS / "RESULTS.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
