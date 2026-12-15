from churn.business import Supuestos, beneficio_esperado


def test_ejemplo_de_la_guia():
    s = Supuestos(p_acepta=0.3, horizonte_meses=12, descuento_pct=0.2,
                  meses_descuento=3, costo_contacto=5)
    # valor = 70 * 12 = 840 ; costo = 70 * 0.2 * 3 + 5 = 47
    assert abs(beneficio_esperado(0.5, 70, s) - (0.5 * 0.3 * 840 - 47)) < 1e-9


def test_sin_riesgo_no_conviene():
    assert beneficio_esperado(0.0, 70, Supuestos()) < 0