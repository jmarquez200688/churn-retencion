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
    st.caption("Son supuestos, no datos del dataset. Muevelo y observar cómo cambia la decisión.")

st.title("¿A quién le ofrezco retención este mes?")
tab_cliente, tab_cartera = st.tabs(["Consultar un cliente", "Cartera del mes"])

with tab_cliente:
    cid = st.selectbox("Cliente (sus datos se cargan abajo y puedes editarlos)", clientes[C.ID_COL])
    base = clientes.set_index(C.ID_COL).loc[cid]

    with st.form("form_cliente"):
        col1, col2, col3 = st.columns(3)
        datos = {
            "tenure": col1.number_input("Meses como cliente", 0, 100, int(base["tenure"]), key=f"tenure_{cid}"),
            "MonthlyCharges": col2.number_input("Cuota mensual (USD)", 0.0, 500.0, float(base["MonthlyCharges"]), key=f"mc_{cid}"),
            "TotalCharges": col3.number_input("Total facturado (USD)", 0.0, 20000.0, float(base["TotalCharges"]), key=f"tc_{cid}"),
        }
        columnas = [col1, col2, col3]
        for i, var in enumerate(CAT_COLS):
            opciones = sorted(clientes[var].unique())
            datos[var] = columnas[i % 3].selectbox(
                var, opciones, index=opciones.index(base[var]), key=f"{var}_{cid}"
            )
        consultar = st.form_submit_button("Consultar modelo", type="primary")

    if consultar:
        st.session_state["consulta"] = {"cid": cid, "datos": datos}

with tab_cliente:
    if "consulta" in st.session_state:
        consulta = st.session_state["consulta"]
        X = pd.DataFrame([consulta["datos"]])[FEATURES]
        p = float(pipe.predict_proba(X)[0, 1])
        cuota = float(X["MonthlyCharges"].iloc[0])
        valor = float(valor_cliente(cuota, s))
        costo = float(costo_oferta(cuota, s))
        benef = float(beneficio_esperado(p, cuota, s))

        st.subheader(f"Resultado para {consulta['cid']}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("P(churn)", f"{p:.0%}")
        m2.metric("Valor del cliente", f"USD {valor:,.0f}")
        m3.metric("Costo de la oferta", f"USD {costo:,.0f}")
        m4.metric("Beneficio esperado", f"USD {benef:,.0f}")
        if benef > 0:
            st.success(f"Recomendación: CONTACTAR. Se espera ganar USD {benef:,.0f}.")
        else:
            st.warning(f"Recomendación: NO contactar. La oferta cuesta más de lo que se espera recuperar (USD {benef:,.0f}).")

        g1, g2 = st.columns(2)
        with g1:
            tasas = np.linspace(0, 1, 101)
            curva = beneficio_esperado(p, cuota, replace(s, p_acepta=tasas))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=tasas, y=curva, mode="lines", name="Beneficio"))
            fig.add_trace(go.Scatter(x=[s.p_acepta], y=[benef], mode="markers",
                                     marker_size=12, name="Supuesto actual"))
            fig.add_hline(y=0, line_dash="dash", line_color="gray")
            fig.update_layout(title="Beneficio esperado según la tasa de aceptación",
                              xaxis_title="P(acepta la oferta)", yaxis_title="USD",
                              xaxis_tickformat=".0%")
            st.plotly_chart(fig)
        with g2:
            st.markdown("**¿Por qué este riesgo?** (SHAP)")
            sv = explicar(pipe, explainer, X)
            shap.plots.waterfall(sv[0], max_display=10, show=False)
            st.pyplot(plt.gcf(), clear_figure=True)
        st.dataframe(top_factores(sv[0]), hide_index=True)
    else:
        st.info("Escoge un cliente, revisa el formulario y presiona **Consultar modelo**.")

with tab_cartera:
    p_todos = pipe.predict_proba(clientes[FEATURES])[:, 1]
    cartera = clientes[[C.ID_COL, "tenure", "Contract", "MonthlyCharges"]].copy()
    cartera["P(churn)"] = p_todos.round(3)
    cartera["Beneficio esperado (USD)"] = beneficio_esperado(
        p_todos, cartera["MonthlyCharges"].to_numpy(), s
    ).round(2)
    cartera["Contactar"] = cartera["Beneficio esperado (USD)"] > 0
    cartera = cartera.sort_values("Beneficio esperado (USD)", ascending=False)
    a_contactar = cartera[cartera["Contactar"]]

    k1, k2, k3 = st.columns(3)
    k1.metric("Clientes a contactar", f"{len(a_contactar):,} de {len(cartera):,}")
    k2.metric("Ganancia esperada", f"USD {a_contactar['Beneficio esperado (USD)'].sum():,.0f}")
    k3.metric("Costo de la campaña", f"USD {costo_oferta(a_contactar['MonthlyCharges'], s).sum():,.0f}")

    acumulado = cartera["Beneficio esperado (USD)"].cumsum().to_numpy()
    fig = go.Figure(go.Scatter(x=np.arange(1, len(acumulado) + 1), y=acumulado, mode="lines"))
    fig.add_vline(x=len(a_contactar), line_dash="dash", line_color="gray",
                  annotation_text="Corte recomendado")
    fig.update_layout(title="Beneficio esperado acumulado",
                      xaxis_title="Clientes contactados (de mayor a menor beneficio)",
                      yaxis_title="USD")
    st.plotly_chart(fig)

    st.dataframe(cartera, hide_index=True)
    st.download_button("Descargar lista de contacto (CSV)",
                       a_contactar.to_csv(index=False).encode("utf-8"),
                       file_name="clientes_a_contactar.csv", mime="text/csv")