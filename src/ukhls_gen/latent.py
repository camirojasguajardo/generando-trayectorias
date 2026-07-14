"""Exploracion del espacio latente z de un modelo entrenado (GCVAE o CVAE):
extraer z para toda la poblacion, chequear que tenga estructura real (no
ruido), clusterizar, caracterizar los clusters en las variables originales,
y correlacionar z con el perfil sociodemografico c (deberia ser debil - si
no lo es, el encoder no separo bien c de z)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from ukhls_gen.dataset import PanelSpec, encode_split


@torch.no_grad()
def encode_population(
    model: torch.nn.Module,
    dynamic: pd.DataFrame,
    conditions: pd.DataFrame,
    spec: PanelSpec,
    codebooks: dict,
    stats: dict,
    pidp_ids: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Pasa a TODA la poblacion (no solo un split) por el encoder ya
    entrenado, reusando los codebooks/estandarizacion ajustados en train
    (no se refitea nada, para que la codificacion sea la misma que vio el
    modelo). Devuelve (mu, pidp_ids_ordenados) - mu es la MEDIA de q(z|x,c),
    no una muestra, para que la exploracion sea determinista."""
    model.eval()
    tensors = encode_split(dynamic, conditions, spec, codebooks, stats, pidp_ids)
    mu, _logvar = model.encode(tensors.x_cont, tensors.x_cat, tensors.c_cont, tensors.c_cat)
    return mu.numpy(), tensors.pidp.numpy()


def latent_variance_report(z: np.ndarray) -> pd.DataFrame:
    """Varianza y desvio por dimension de z, para detectar dimensiones
    colapsadas (varianza ~0: el decoder las ignora) antes de interpretar
    nada de la estructura."""
    return pd.DataFrame(
        {"var": z.var(axis=0), "std": z.std(axis=0), "mean": z.mean(axis=0)},
        index=[f"z{i}" for i in range(z.shape[1])],
    )


def cluster_sweep(z: np.ndarray, k_range: range = range(3, 9), seed: int = 0) -> pd.DataFrame:
    """K-means para cada k en k_range; silhouette score e inertia (metodo
    del codo) para elegir un k razonable."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(z)
        sil = silhouette_score(z, km.labels_)
        rows.append({"k": k, "silhouette": sil, "inertia": km.inertia_})
    return pd.DataFrame(rows)


def cluster_profile(
    z: np.ndarray,
    pidp_ids: np.ndarray,
    k: int,
    dynamic: pd.DataFrame,
    conditions: pd.DataFrame,
    spec: PanelSpec,
    seed: int = 0,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Clusteriza con k fijo y caracteriza cada cluster en las variables
    ORIGINALES (no z): para continuas, nivel promedio (media sobre las 15
    olas), tendencia (ola 15 - ola 1, promediada por persona) y volatilidad
    (desvio residual tras sacar la tendencia lineal, via
    `trajectory_features`); para categoricas, la categoria mas comun EN
    TODAS LAS OLAS (pooled persona-ola, no solo la primera - ver nota mas
    abajo) y la tasa de transicion ola-a-ola (via
    `categorical_transition_rate`). Tambien resume el perfil de condicion
    (c) de cada cluster, como chequeo de que los clusters no sean solo un
    proxy de c.

    Nota sobre las categoricas: usar solo la ola 1 para la moda distorsiona
    el perfil en un panel de 15 anios donde la gente envejece/se jubila -
    "pooled" (todas las celdas persona-ola) da una imagen mas representativa
    del panel completo."""
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(z)
    labels = km.labels_

    sub_dynamic = dynamic[dynamic["pidp"].isin(pidp_ids)].copy()
    waves = sorted(sub_dynamic["wave"].unique())
    first_wave, last_wave = waves[0], waves[-1]

    cluster_of = pd.Series(labels, index=pidp_ids, name="cluster")
    traj_feats = trajectory_features(dynamic, spec, pidp_ids, waves)
    trans_rates = categorical_transition_rate(dynamic, spec, pidp_ids, waves)

    rows = []
    for c in range(k):
        members = cluster_of[cluster_of == c].index
        row: dict = {"cluster": c, "n": len(members)}
        sub = sub_dynamic[sub_dynamic["pidp"].isin(members)]

        for var in spec.dynamic_continuous:
            per_person_mean = sub.groupby("pidp")[var].mean()
            row[f"{var}_nivel"] = per_person_mean.mean()
            wide = sub.pivot(index="pidp", columns="wave", values=var)
            row[f"{var}_tendencia"] = (wide[last_wave] - wide[first_wave]).mean()
            row[f"{var}_volatilidad"] = traj_feats.loc[members, f"{var}_vol"].mean()

        for var in spec.dynamic_categorical:
            row[f"{var}_moda_pooled"] = sub[var].mode().iloc[0]
            row[f"{var}_tasa_transicion"] = trans_rates.loc[members, f"{var}_transition_rate"].mean()

        cond_sub = conditions.loc[conditions.index.isin(members)]
        for var in spec.condition_continuous:
            row[f"{var}_promedio"] = cond_sub[var].mean()
        for var in spec.condition_categorical:
            row[f"{var}_moda"] = cond_sub[var].mode().iloc[0]

        rows.append(row)

    return labels, pd.DataFrame(rows).set_index("cluster")


def categorical_transition_rate(
    dynamic: pd.DataFrame, spec: PanelSpec, pidp_ids: np.ndarray, waves: list[int] | None = None
) -> pd.DataFrame:
    """Analogo categorico de la volatilidad continua: para cada persona y
    cada variable categorica dinamica, fraccion de transiciones ola-a-ola
    (entre olas consecutivas ambas observadas) en las que la categoria
    cambio. 0 = nunca cambia de categoria: 1 = cambia en cada ola."""
    waves = waves or sorted(dynamic["wave"].unique())
    sub = dynamic[dynamic["pidp"].isin(pidp_ids)]

    out: dict[str, np.ndarray] = {}
    for var in spec.dynamic_categorical:
        wide = sub.pivot(index="pidp", columns="wave", values=var).reindex(index=pidp_ids, columns=waves)
        arr = wide.to_numpy()
        mask = ~pd.isna(arr)

        rate = np.full(len(pidp_ids), np.nan)
        for i in range(len(pidp_ids)):
            valid_idx = np.where(mask[i])[0]
            if valid_idx.shape[0] < 2:
                continue
            vals = arr[i, valid_idx]
            consecutive = np.diff(valid_idx) == 1  # solo cuenta transiciones entre olas realmente consecutivas
            changed = vals[:-1] != vals[1:]
            denom = consecutive.sum()
            rate[i] = (changed & consecutive).sum() / denom if denom > 0 else np.nan

        out[f"{var}_transition_rate"] = rate

    return pd.DataFrame(out, index=pidp_ids)


def latent_condition_association(
    z: np.ndarray, pidp_ids: np.ndarray, conditions: pd.DataFrame, spec: PanelSpec
) -> pd.DataFrame:
    """Para cada dimension de z: correlacion de Pearson con las condiciones
    continuas, eta^2 (proporcion de varianza de z explicada por el grupo)
    con las condiciones categoricas. Deberia ser debil en general - si el
    encoder separo bien z de c, z no deberia poder "adivinar" el perfil."""
    cond = conditions.loc[pidp_ids]
    rows = []
    for i in range(z.shape[1]):
        zi = z[:, i]
        row: dict = {"dim": f"z{i}"}
        for var in spec.condition_continuous:
            row[f"corr_{var}"] = np.corrcoef(zi, cond[var].to_numpy())[0, 1]
        for var in spec.condition_categorical:
            groups = cond[var].to_numpy()
            valid = ~pd.isna(groups)
            zi_valid, groups_valid = zi[valid], groups[valid]
            grand_mean = zi_valid.mean()
            ss_total = ((zi_valid - grand_mean) ** 2).sum()
            ss_between = sum(
                (groups_valid == g).sum() * (zi_valid[groups_valid == g].mean() - grand_mean) ** 2
                for g in np.unique(groups_valid)
            )
            row[f"eta2_{var}"] = ss_between / ss_total if ss_total > 0 else 0.0
        rows.append(row)
    return pd.DataFrame(rows).set_index("dim")


def trajectory_features(
    dynamic: pd.DataFrame, spec: PanelSpec, pidp_ids: np.ndarray, waves: list[int] | None = None
) -> pd.DataFrame:
    """Para cada persona y cada variable continua, tres resumenes de la
    FORMA de su trayectoria real a lo largo de las 15 olas (no del nivel):
    - `_slope`: pendiente de una regresion lineal simple contra el indice de
      ola (mejora/empeora con el tiempo, y que tan rapido).
    - `_vol`: desvio de los residuos despues de sacar esa tendencia lineal
      (cuanto fluctua mas alla de cualquier tendencia - estable vs volatil).
    - `_timing`: posicion relativa (0=ola 1, 1=ola 15) del salto absoluto
      mas grande entre olas consecutivas (cambia temprano vs tarde en el
      panel).
    Personas con menos de 3 olas observadas para una variable quedan NaN en
    esa variable."""
    waves = waves or sorted(dynamic["wave"].unique())
    t = np.arange(len(waves), dtype=float)
    sub = dynamic[dynamic["pidp"].isin(pidp_ids)]

    out: dict[str, np.ndarray] = {}
    for var in spec.dynamic_continuous:
        wide = sub.pivot(index="pidp", columns="wave", values=var).reindex(index=pidp_ids, columns=waves)
        arr = wide.to_numpy(dtype=float)
        mask = ~np.isnan(arr)

        slope = np.full(len(pidp_ids), np.nan)
        vol = np.full(len(pidp_ids), np.nan)
        timing = np.full(len(pidp_ids), np.nan)

        for i in range(len(pidp_ids)):
            valid = mask[i]
            if valid.sum() < 3:
                continue
            ti, xi = t[valid], arr[i, valid]
            design = np.vstack([ti, np.ones_like(ti)]).T
            coef, *_ = np.linalg.lstsq(design, xi, rcond=None)
            slope[i] = coef[0]
            vol[i] = (xi - design @ coef).std()

            diffs = np.abs(np.diff(xi))
            jump = int(np.argmax(diffs))
            timing[i] = (ti[jump] + ti[jump + 1]) / 2 / (len(waves) - 1)

        out[f"{var}_slope"] = slope
        out[f"{var}_vol"] = vol
        out[f"{var}_timing"] = timing

    return pd.DataFrame(out, index=pidp_ids)


def correlate_features_with_z(
    z: np.ndarray, z_dims: list[int], features: pd.DataFrame, pidp_ids: np.ndarray
) -> pd.DataFrame:
    """Correlacion de Pearson (pares completos, ignora NaN) entre cada
    dimension de z pedida y cada feature de trayectoria."""
    z_df = pd.DataFrame(z[:, z_dims], index=pidp_ids, columns=[f"z{d}" for d in z_dims])
    combined = z_df.join(features)
    return combined.corr().loc[features.columns, z_df.columns]


def pca_2d(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Proyeccion PCA a 2D de z, para inspeccion visual. Devuelve
    (coords (N,2), varianza explicada por cada componente)."""
    pca = PCA(n_components=2)
    coords = pca.fit_transform(z)
    return coords, pca.explained_variance_ratio_


def umap_2d(z: np.ndarray, seed: int = 0) -> np.ndarray:
    """Proyeccion UMAP a 2D de z (no lineal, preserva mejor la estructura
    local/de clusters que PCA a costa de que las distancias globales entre
    clusters no sean directamente interpretables). Requiere `umap-learn`."""
    import umap

    reducer = umap.UMAP(n_components=2, random_state=seed)
    return reducer.fit_transform(z)


def tsne_2d(z: np.ndarray, seed: int = 0) -> np.ndarray:
    """Proyeccion t-SNE a 2D de z (no lineal, como UMAP - agrupa bien
    localmente pero ni las distancias entre clusters ni el tamano relativo
    de cada cluster son directamente interpretables). Mas lento que UMAP
    para poblaciones grandes; via `sklearn`, no agrega dependencias
    nuevas."""
    from sklearn.manifold import TSNE

    reducer = TSNE(n_components=2, random_state=seed, init="pca")
    return reducer.fit_transform(z)


def comparison_table(
    labels: np.ndarray,
    pidp_ids: np.ndarray,
    dynamic: pd.DataFrame,
    conditions: pd.DataFrame,
    value_maps: dict[str, dict[int, str]],
) -> pd.DataFrame:
    """Tabla comparativa de clusters con un conjunto curado de indicadores,
    todos en unidades directamente interpretables (%, categorias
    decodificadas a texto) - pensada para PRESENTAR/comparar clusters de un
    vistazo, no para volver a derivar analisis desde cero. Complementa (no
    reemplaza) a `cluster_profile()`, que tiene el detalle completo por
    variable.

    `% urbano` usa la MODA POR PERSONA (su categoria mas frecuente en sus 15
    olas), a diferencia de las demas variables categoricas (que usan el
    pooled directo de todas las celdas persona-ola): `urban_dv` resulto
    tener ruido de medicion real a nivel individual (verificado en
    `data/processed/panel_v1_dynamic.parquet`) - de las 1.494 personas de
    uno de los clusters, solo 5 tienen clasificacion urbana estable en las
    15 olas, y de las 220 clasificadas "urbano" en la ola 1 solo 21 lo
    siguen siendo en la ola 15 (con varias yendo y viniendo entre categorias
    mas de una vez) - no tiene la forma de un evento de reclasificacion
    puntual, tiene forma de ruido ola-a-ola en la variable. Ni "solo ola 1"
    (podria ser una medicion ruidosa de esa ola en particular) ni "pooled
    todas las celdas" (queda dominado por el ruido) son ideales aca; la
    moda por persona es mas robusta a un par de mediciones ruidosas
    puntuales que cualquiera de las dos."""
    cluster_of = pd.Series(labels, index=pidp_ids, name="cluster")
    sub = dynamic[dynamic["pidp"].isin(pidp_ids)].copy()
    sub["cluster"] = sub["pidp"].map(cluster_of)
    cond = conditions.loc[pidp_ids].copy()
    cond["cluster"] = cluster_of

    from ukhls_gen.dataset import PanelSpec

    spec = PanelSpec()
    traj = trajectory_features(dynamic, spec, pidp_ids)
    trans = categorical_transition_rate(dynamic, spec, pidp_ids)

    # moda POR PERSONA de urban_dv (mas robusta al ruido ola-a-ola que "pooled" o "solo ola 1")
    urban_mode_per_person = sub.groupby("pidp")["urban_dv"].agg(lambda s: s.mode().iloc[0])

    k = int(labels.max()) + 1
    rows = {}
    for c in range(k):
        members = cluster_of[cluster_of == c].index
        sub_c = sub[sub["cluster"] == c]
        cond_c = cond[cond["cluster"] == c]
        jbstat_mode = sub_c["jbstat"].mode().iloc[0]
        mastat_mode = sub_c["mastat_dv"].mode().iloc[0]

        rows[c] = {
            "n": len(members),
            "% mujeres": (cond_c["sex_dv"] == 2).mean() * 100,
            "edad promedio": cond_c["age_dv"].mean(),
            "% urbano (moda por persona)": (urban_mode_per_person.loc[members] == 1).mean() * 100,
            "situacion laboral dominante": value_maps.get("jbstat", {}).get(jbstat_mode, jbstat_mode),
            "% enfermedad larga duracion": (sub_c["health"] == 1).mean() * 100,
            "estado civil dominante": value_maps.get("mastat_dv", {}).get(mastat_mode, mastat_mode),
            "ingreso neto: nivel (GBP/mes)": sub_c.groupby("pidp")["fimnnet_dv"].mean().mean(),
            "ingreso neto: volatilidad": traj.loc[members, "fimnnet_dv_vol"].mean(),
            "salud mental GHQ (mas alto = peor)": sub_c.groupby("pidp")["scghq1_dv"].mean().mean(),
            "satisfaccion de vida (1-7)": sub_c.groupby("pidp")["sclfsato"].mean().mean(),
            "tasa transicion laboral (%)": trans.loc[members, "jbstat_transition_rate"].mean() * 100,
            "tasa transicion marital (%)": trans.loc[members, "mastat_dv_transition_rate"].mean() * 100,
        }
    return pd.DataFrame(rows).round(1)
