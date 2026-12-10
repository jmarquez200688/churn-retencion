"""Beneficio esperado de ofrecer retención a un cliente."""
from dataclasses import dataclass

import numpy as np

from churn import config as C


@dataclass
class Supuestos:
    p_acepta: float = C.P_ACEPTA
    horizonte_meses: int = C.HORIZONTE_MESES
    descuento_pct: float = C.DESCUENTO_PCT
    meses_descuento: int = C.MESES_DESCUENTO
    costo_contacto: float = C.COSTO_CONTACTO


def valor_cliente(monthly, s: Supuestos):
    return monthly * s.horizonte_meses


def costo_oferta(monthly, s: Supuestos):
    return monthly * s.descuento_pct * s.meses_descuento + s.costo_contacto


def beneficio_esperado(p_churn, monthly, s: Supuestos):
    """P(churn) x P(acepta) x valor - costo. Contactar solo si es > 0."""
    return p_churn * s.p_acepta * valor_cliente(monthly, s) - costo_oferta(monthly, s)


def beneficio_realizado(y_true, contactar, monthly, s: Supuestos):
    """Beneficio usando lo que realmente pasó (y_true): sirve para evaluar estrategias."""
    salvado = y_true * s.p_acepta * valor_cliente(monthly, s)
    return np.where(contactar, salvado - costo_oferta(monthly, s), 0.0)