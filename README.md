# Retención de clientes (churn)

App que recomienda a qué clientes ofrecer retención y estima el beneficio. En construcción.

# stack:
Python, XGBoost, SHAP, Streamlit.

# ROC-AUC
Alrededor de 0,84 es lo esperable en este dataset. Si XGBoost no le gana a la logística por mucho, está bien: decilo en el README, es honesto y suma puntos.

Retención de clientes: ¿a quién le ofrezco un descuento?
App en vivo: https://churn-retencion-jmarquez.streamlit.app/

![Captura de la app](reports/figures/app.png)

El problema
Una telco pierde ~26 % de sus clientes. Ofrecer descuento a todos es caro; no ofrecer a nadie, también.
Esta app decide a quién contactar este mes y cuánto se gana, cliente por cliente.

Resultado
Sobre [1.409] clientes que el modelo nunca vio:


Estrategia	Contactados	Beneficio (USD)
No contactar a nadie	0	0
Contactar a todos	[1409]	[36748.0]
Umbral P(churn) >= 0,5	[299]	[39733.0]
Beneficio esperado > 0 (este proyecto)	[667]	[51972.0]
![Curva de beneficio](reports/figures/curva_beneficio.png)

Cómo decide
Beneficio = P(churn) x P(acepta) x valor del cliente - costo de la oferta. Se contacta solo si es > 0.

P(churn): XGBoost (ROC-AUC [0,8x] en test), probabilidades revisadas con curva de calibración.
Supuestos (ajustables en la app): P(acepta) = 30 %, valor = 12 meses de cuota,
oferta = 20 % de descuento por 3 meses + USD 5 de contacto.

Explicación: SHAP muestra qué variables empujan el riesgo de cada cliente.
Hallazgos
[01_eda.ipynb]
[02_shap.ipynb]
Limitaciones y próximos pasos
P(acepta) y el costo son supuestos; con datos de campañas reales se estimarían.
Se asume que quien acepta no se va y que el costo se paga siempre.
Próximo paso: modelar el uplift (efecto real de la oferta) en vez de solo el riesgo.
Correrlo localmente
git clone https://github.com/jmarquez200688/churn-retencion.git
cd churn-retencion
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
# descargar el CSV de Kaggle en data/raw/
python -m churn.train
streamlit run streamlit_app.py

Estructura
```text
churn-retencion/
├── churn/                     # código del proyecto
│   ├── config.py              # rutas y supuestos de negocio
│   ├── data.py                # carga y limpieza de datos
│   ├── business.py            # fórmula de beneficio esperado
│   ├── train.py               # entrenamiento y evaluación en USD
│   └── explain.py             # explicaciones SHAP
├── data/
│   ├── raw/                   # CSV de Kaggle (no se sube a git)
│   └── sample/                # clientes de ejemplo para la app
├── models/                    # modelo entrenado y métricas
├── notebooks/                 # EDA y análisis SHAP
├── reports/figures/           # gráficos y captura de la app
├── tests/                     # pruebas de la fórmula de beneficio
├── streamlit_app.py           # la app
├── requirements.txt
├── CHANGELOG.md
└── README.md
```

Stack
Python, pandas, scikit-learn, XGBoost, SHAP, Streamlit, Plotly. Flujo de trabajo con git flow.

Datos
Telco Customer Churn (IBM, vía Kaggle).