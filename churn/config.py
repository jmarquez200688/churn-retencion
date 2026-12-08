"""Rutas del proyecto y supuestos de negocio."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DATA_SAMPLE = ROOT / "data" / "sample" / "clientes_ejemplo.csv"
MODEL_PATH = ROOT / "models" / "churn_pipeline.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"
FIGURES = ROOT / "reports" / "figures"

TARGET = "Churn"
ID_COL = "customerID"
RANDOM_STATE = 42

# --- SUPUESTOS DE NEGOCIO (ajustables desde la app) ---
P_ACEPTA = 0.30          # probabilidad de que el cliente acepte la oferta
HORIZONTE_MESES = 12     # meses de ingreso que se salvan si se queda
DESCUENTO_PCT = 0.20     # descuento sobre la cuota mensual
MESES_DESCUENTO = 3      # meses que dura el descuento
COSTO_CONTACTO = 5.0     # USD por cliente contactado