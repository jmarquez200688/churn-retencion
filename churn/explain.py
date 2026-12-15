"""Explicaciones SHAP para el pipeline (preprocesador + XGBoost)."""
import pandas as pd
import shap


def nombres_variables(pipe):
    nombres = pipe.named_steps["pre"].get_feature_names_out()
    return [n.split("__", 1)[1] for n in nombres]   # quita el prefijo num__ / cat__


def crear_explainer(pipe):
    return shap.TreeExplainer(pipe.named_steps["model"])


def explicar(pipe, explainer, X: pd.DataFrame):
    """Devuelve un shap.Explanation con una fila por cliente."""
    Xt = pipe.named_steps["pre"].transform(X)
    sv = explainer(Xt)
    sv.feature_names = nombres_variables(pipe)
    return sv


def top_factores(sv_fila, n=5) -> pd.DataFrame:
    """Las n variables que más pesan en la predicción de UN cliente."""
    df = pd.DataFrame({"variable": sv_fila.feature_names, "impacto": sv_fila.values})
    df["dirección"] = df["impacto"].map(lambda v: "aumenta el riesgo" if v > 0 else "reduce el riesgo")
    return df.reindex(df["impacto"].abs().sort_values(ascending=False).index).head(n)