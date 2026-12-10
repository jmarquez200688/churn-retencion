"""Entrena el modelo, evalúa estrategias en USD y guarda los artefactos.
Uso (desde la raíz del repo): python -m churn.train
"""
import json
from dataclasses import asdict

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from churn import config as C
from churn.business import Supuestos, beneficio_esperado, beneficio_realizado
from churn.data import CAT_COLS, FEATURES, NUM_COLS, load_clean


def build_preprocessor(scale=False):
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num, NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])


def build_baseline():
    return Pipeline([("pre", build_preprocessor(scale=True)),
                     ("model", LogisticRegression(max_iter=1000))])


def build_xgb():
    model = XGBClassifier(
        n_estimators=400, learning_rate=0.03, max_depth=4,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        eval_metric="logloss", random_state=C.RANDOM_STATE,
    )
    return Pipeline([("pre", build_preprocessor()), ("model", model)])


def main():
    df = load_clean()
    X, y = df[FEATURES], df[C.TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=C.RANDOM_STATE
    )

    # 1) Comparar contra una línea base con validación cruzada
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.RANDOM_STATE)
    for nombre, pipe in {"Regresión logística": build_baseline(), "XGBoost": build_xgb()}.items():
        auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        print(f"{nombre:22s} ROC-AUC CV = {auc.mean():.3f} ± {auc.std():.3f}")

    # 2) Modelo final y métricas en test
    pipe = build_xgb().fit(X_train, y_train)
    p_test = pipe.predict_proba(X_test)[:, 1]
    metricas = {
        "roc_auc": roc_auc_score(y_test, p_test),
        "pr_auc": average_precision_score(y_test, p_test),
        "brier": brier_score_loss(y_test, p_test),
    }
    print("Test:", {k: round(v, 3) for k, v in metricas.items()})

    # 3) Estrategias de contacto evaluadas en USD
    s = Supuestos()
    monthly = X_test["MonthlyCharges"].to_numpy()
    y_real = y_test.to_numpy()
    benef = beneficio_esperado(p_test, monthly, s)
    estrategias = {
        "No contactar a nadie": np.zeros(len(p_test), dtype=bool),
        "Contactar a todos": np.ones(len(p_test), dtype=bool),
        "Umbral P(churn) >= 0,5": p_test >= 0.5,
        "Beneficio esperado > 0": benef > 0,
    }
    resultados = {
        nombre: {
            "contactados": int(mask.sum()),
            "beneficio_usd": round(float(beneficio_realizado(y_real, mask, monthly, s).sum()), 0),
        }
        for nombre, mask in estrategias.items()
    }
    print(pd.DataFrame(resultados).T)

    # 4) Gráficos para el README
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    frac, pred = calibration_curve(y_test, p_test, n_bins=10)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.plot(pred, frac, "o-")
    ax.set(xlabel="P(churn) predicha", ylabel="Proporción real de churn", title="Calibración")
    fig.savefig(C.FIGURES / "calibracion.png", dpi=120, bbox_inches="tight")

    orden = np.argsort(-benef)
    real = beneficio_realizado(y_real[orden], np.ones(len(orden), dtype=bool), monthly[orden], s)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.arange(1, len(real) + 1), np.cumsum(real))
    ax.axvline((benef > 0).sum(), linestyle="--", color="gray", label="Corte: beneficio esperado > 0")
    ax.set(xlabel="Clientes contactados (ordenados por beneficio esperado)",
           ylabel="Beneficio acumulado (USD)")
    ax.legend()
    fig.savefig(C.FIGURES / "curva_beneficio.png", dpi=120, bbox_inches="tight")

    # 5) Guardar artefactos
    C.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, C.MODEL_PATH)
    C.DATA_SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    df.loc[X_test.index].drop(columns=[C.TARGET]).to_csv(C.DATA_SAMPLE, index=False)
    meta = {
        "metricas_test": metricas,
        "estrategias_test": resultados,
        "supuestos": asdict(s),
        "versiones": {"xgboost": xgboost.__version__, "scikit-learn": sklearn.__version__},
    }
    C.METADATA_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Modelo guardado en", C.MODEL_PATH)


if __name__ == "__main__":
    main()