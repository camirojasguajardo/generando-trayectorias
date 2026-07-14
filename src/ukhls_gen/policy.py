"""Simulacion de politica (contrafactual) con un GCVAE ya entrenado:
codifica la trayectoria REAL de una persona a su z, decodifica dos veces
con el mismo z (una con su condicion c real, otra con c modificado segun
la intervencion) y compara las trayectorias resultantes. El efecto
simulado es la diferencia atribuible a c, con la variacion idiosincratica
de la persona (z) mantenida fija."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ukhls_gen.dataset import PanelSpec


@torch.no_grad()
def encode_real(model: torch.nn.Module, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """mu, logvar de q(z|x,c) sobre datos reales. Se usa mu (no una muestra
    de z) en todo el analisis, para no mezclar el efecto de la intervencion
    con ruido de muestreo del encoder."""
    return model.encode(batch["x_cont"], batch["x_cat"], batch["c_cont"], batch["c_cat"])


@torch.no_grad()
def decode_deterministic(
    model: torch.nn.Module, z: torch.Tensor, c_cont: torch.Tensor, c_cat: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decodifica (z,c) a una trayectoria DETERMINISTA: mu para las
    continuas (no se le suma ruido gaussiano), argmax de los logits para
    las categoricas (no se samplea de la ccopula). Evita que la
    comparacion factual/contrafactual se contamine con ruido de muestreo -
    con el mismo z, la unica diferencia entre las dos decodificaciones es
    el cambio en c."""
    mu, _sigma, cat_logits, _omega, _a = model.decode(z, c_cont, c_cat)
    cat = torch.stack([logits.argmax(dim=-1) for logits in cat_logits], dim=-1)
    return mu, cat


def modify_condition(
    c_cat: torch.Tensor, spec: PanelSpec, codebooks: dict[str, dict[int, int]], var: str, new_raw_code: int
) -> torch.Tensor:
    """Copia c_cat reemplazando la columna `var` por el indice de modelo
    correspondiente a `new_raw_code` (codigo Stata original, no el indice
    ya remapeado) - para todas las personas del batch."""
    col = spec.condition_categorical.index(var)
    new_index = codebooks[var][new_raw_code]
    c_cat_new = c_cat.clone()
    c_cat_new[:, col] = new_index
    return c_cat_new


def trajectory_metrics(
    cont: torch.Tensor, cat: torch.Tensor, spec: PanelSpec, employed_code: int
) -> pd.DataFrame:
    """8 metricas resumen por trayectoria (una fila por persona):
    - ingreso neto / laboral: nivel (media en las 15 olas) y volatilidad
      (desvio de la curva de medias del modelo a traves de las olas - estas
      trayectorias son deterministas dado (z,c), asi que "volatilidad" aca
      es cuanto fluctua la prediccion central del modelo entre olas, no
      ruido de muestreo).
    - GHQ promedio, satisfaccion promedio, finnow promedio.
    - proporcion de olas en `employed_code` (jbstat) - empleo estable.
    `employed_code` es el indice YA REMAPEADO (ver codebooks), no el codigo
    Stata original."""
    idx = {var: i for i, var in enumerate(spec.dynamic_continuous)}
    cont_np = cont.numpy()

    def level_vol(var: str) -> tuple[np.ndarray, np.ndarray]:
        series = cont_np[:, :, idx[var]]
        return series.mean(axis=1), series.std(axis=1)

    net_level, net_vol = level_vol("fimnnet_dv")
    lab_level, lab_vol = level_vol("fimnlabnet_dv")
    ghq_level, _ = level_vol("scghq1_dv")
    sat_level, _ = level_vol("sclfsato")
    finnow_level, _ = level_vol("finnow")

    jbstat_col = spec.dynamic_categorical.index("jbstat")
    pct_employed = (cat[:, :, jbstat_col].numpy() == employed_code).mean(axis=1)

    return pd.DataFrame({
        "ingreso_neto_nivel": net_level,
        "ingreso_neto_volatilidad": net_vol,
        "ingreso_laboral_nivel": lab_level,
        "ingreso_laboral_volatilidad": lab_vol,
        "ghq_promedio": ghq_level,
        "satisfaccion_promedio": sat_level,
        "pct_olas_empleo_estable": pct_employed,
        "finnow_promedio": finnow_level,
    })


def counterfactual_effect(factual: pd.DataFrame, counterfactual: pd.DataFrame) -> pd.DataFrame:
    """Contrafactual - factual, por persona y por metrica. Index alineado
    por posicion - factual y counterfactual deben venir del mismo batch,
    mismo orden."""
    return counterfactual.reset_index(drop=True) - factual.reset_index(drop=True)
