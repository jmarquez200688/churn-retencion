"""App de retención de clientes. Ejecutar: streamlit run streamlit_app.py"""
from dataclasses import replace

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from churn import config as C
from churn.business import Supuestos, beneficio_esperado, costo_oferta, valor_cliente
from churn.data import CAT_COLS, FEATURES, clean
from churn.explain import crear_explainer, explicar, top_factores

st.set_page_config(page_title="Retención de clientes", layout="wide")


@st.cache_resource          # el modelo se carga una sola vez, no en cada clic
def cargar_modelo():
    pipe = joblib.load(C.MODEL_PATH)
    return pipe, crear_explainer(pipe)


@st.cache_data
def cargar_clientes():
    return clean(pd.read_csv(C.DATA_SAMPLE))


pipe, explainer = cargar_modelo()
clientes = cargar_clientes()

with st.sidebar:
    st.header("Supuestos de negocio")
    s = Supuestos(
        p_acepta=st.slider("P(acepta la oferta)", 0.05, 0.90, C.P_ACEPTA, 0.05),
        horizonte_meses=st.slider("Horizonte de valor (meses)", 3, 36, C.HORIZONTE_MESES),
        descuento_pct=st.slider("Descuento ofrecido", 0.0, 0.5, C.DESCUENTO_PCT, 0.05),
        meses_descuento=st.slider("Meses de descuento", 1, 12, C.MESES_DESCUENTO),
        costo_contacto=st.number_input("Costo de contacto (USD)", 0.0, 100.0, C.COSTO_CONTACTO, 1.0),
    )
    st.caption("Son supuestos, no datos del dataset. Movelos y mirá cómo cambia la decisión.")

st.title("¿A quién le ofrezco retención este mes?")
tab_cliente, tab_cartera = st.tabs(["Consultar un cliente", "Cartera del mes"])