# Exploratory helpers for scanning variable completeness and panel
# retention across UKHLS waves.

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ukhls_gen.io import dta_variable_labels, list_dta_columns, list_wave_files, read_dta
from ukhls_gen.waves import UKHLS_WAVES


def variable_completeness(
    variables: list[str], suffix: str = "indresp", dataset: str = "ukhls"
) -> pd.DataFrame:
    """% of respondents with a valid (non-negative) value for each variable, per wave.

    UKHLS codes missing/inapplicable/don't-know/refused responses as negative
    integers, so `value >= 0` is the standard validity check.
    """
    rows = []
    for wnum, (letter, years) in UKHLS_WAVES.items():
        member = list_wave_files(dataset, wave=letter, suffix=suffix)[0]
        cols = [f"{letter}_{v}" for v in variables]
        df = read_dta(member, columns=cols, convert_categoricals=False)
        rec = {"wave": wnum, "letter": letter, "years": years, "n": len(df)}
        for v in variables:
            col = f"{letter}_{v}"
            rec[v] = round(100 * (df[col] >= 0).sum() / len(df), 1)
        rows.append(rec)
    return pd.DataFrame(rows)


def common_variables(suffix: str = "indresp", dataset: str = "ukhls") -> list[str]:
    """Base variable names (without wave-letter prefix) present in every wave's file.

    Variable names get re-used verbatim across waves aside from the wave-letter
    prefix (e.g. `a_jbstat`, `b_jbstat`, ...), so stripping the prefix and
    intersecting across waves finds the variables that survive the whole panel
    (as opposed to one-off/rotating topic modules).
    """
    var_sets = []
    for _wnum, (letter, _years) in UKHLS_WAVES.items():
        member = list_wave_files(dataset, wave=letter, suffix=suffix)[0]
        cols = list_dta_columns(member)
        stripped = {c[len(letter) + 1 :] if c.startswith(f"{letter}_") else c for c in cols}
        var_sets.append(stripped)
    return sorted(set.intersection(*var_sets))


def response_rates(
    variables: list[str], suffix: str = "indresp", dataset: str = "ukhls"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Response rate per variable, per wave and summarized across waves.

    Only numeric columns are scored (UKHLS's negative-code missing convention
    doesn't apply to string variables, so those are silently dropped). Returns
    (summary, per_wave): `summary` is indexed by variable with mean/min/max %
    response across waves, sorted descending by mean; `per_wave` has waves as
    rows and variables as columns.
    """
    variables_set = set(variables)
    per_wave: dict[int, dict[str, float]] = {}
    for wnum, (letter, _years) in UKHLS_WAVES.items():
        member = list_wave_files(dataset, wave=letter, suffix=suffix)[0]
        # Most variables are wave-prefixed (a_jbstat, b_jbstat, ...), but a few
        # cross-wave identifiers (pidp, pid, ...) are stored unprefixed - resolve
        # the actual column name per variable instead of assuming a prefix.
        col_by_base = {}
        for c in list_dta_columns(member):
            base = c[len(letter) + 1 :] if c.startswith(f"{letter}_") else c
            if base in variables_set:
                col_by_base[base] = c

        df = read_dta(member, columns=list(col_by_base.values()), convert_categoricals=False)
        n = len(df)
        rates = {}
        for base, col in col_by_base.items():
            series = df[col]
            if not pd.api.types.is_numeric_dtype(series):
                continue
            rates[base] = 100 * (series >= 0).sum() / n
        per_wave[wnum] = rates

    per_wave_df = pd.DataFrame(per_wave).T
    per_wave_df.index.name = "wave"

    summary = per_wave_df.agg(["mean", "min", "max"]).T
    summary = summary.sort_values("mean", ascending=False)
    return summary, per_wave_df


SELF_COMPLETION_FLAG_VAR = "scflag_dv"


def self_completion_dependency(
    variables: list[str],
    suffix: str = "indresp",
    dataset: str = "ukhls",
    classification_wave: int = 1,
) -> pd.Series:
    """Flag which variables live in UKHLS's self-completion questionnaire.

    UKHLS runs a separate, more private self-completion section (feelings,
    life satisfaction, mental health/GHQ) alongside the main interviewer-led
    questions; not everyone does it (declines, or proxy interviews skip it
    entirely - see `scflag_dv`, 1 = completed it, anything else = didn't).

    Classification is based on a single wave (default: wave 1) rather than
    averaged across all 15: `scflag_dv` cleanly separates "answered" from
    "didn't" in the early face-to-face waves, but stops being a reliable
    proxy from around wave 5-6 onward as fieldwork shifted toward mixed/web
    self-completion - by wave 7 over a third of people *without* the flag
    still have self-completion answers, so averaging across waves would wash
    out the signal. A variable is flagged True if, in `classification_wave`,
    it's well-answered when self-completion was done (>=70%) but nearly
    always empty when it wasn't (<=20%). Returns a bool Series indexed by
    variable.
    """
    variables_set = set(variables) | {SELF_COMPLETION_FLAG_VAR}
    letter, _years = UKHLS_WAVES[classification_wave]
    member = list_wave_files(dataset, wave=letter, suffix=suffix)[0]
    col_by_base = {}
    for c in list_dta_columns(member):
        base = c[len(letter) + 1 :] if c.startswith(f"{letter}_") else c
        if base in variables_set:
            col_by_base[base] = c

    df = read_dta(member, columns=list(col_by_base.values()), convert_categoricals=False)
    completed = df[col_by_base[SELF_COMPLETION_FLAG_VAR]] == 1
    n_completed, n_not = completed.sum(), (~completed).sum()

    resp_if_completed, resp_if_not_completed = {}, {}
    for base, col in col_by_base.items():
        if base == SELF_COMPLETION_FLAG_VAR:
            continue
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series):
            continue
        valid = series >= 0
        resp_if_completed[base] = 100 * (valid & completed).sum() / n_completed
        resp_if_not_completed[base] = 100 * (valid & ~completed).sum() / n_not

    resp_if_completed = pd.Series(resp_if_completed)
    resp_if_not_completed = pd.Series(resp_if_not_completed)
    return (resp_if_completed >= 70) & (resp_if_not_completed <= 20)


def variable_summary(
    suffix: str = "indresp", dataset: str = "ukhls", label_wave: int | None = None
) -> pd.DataFrame:
    """One row per variable present in all 15 waves: its description and response rate.

    Combines `common_variables()` (which survives every wave) with
    `response_rates()` (how often it's actually answered), whether the
    variable lives in the self-completion questionnaire
    (`self_completion_dependency()`) and a human-readable description pulled
    from one wave's variable labels (default: the most recent wave, since
    wording is occasionally refined over time but the variable's meaning
    stays the same). Sorted by mean response rate, descending - meant to be
    skimmed to decide which questions are worth adding to the model.
    """
    variables = common_variables(suffix, dataset)
    summary, _per_wave = response_rates(variables, suffix, dataset)
    self_completion = self_completion_dependency(variables, suffix, dataset)

    if label_wave is None:
        label_wave = max(UKHLS_WAVES)
    letter, _years = UKHLS_WAVES[label_wave]
    member = list_wave_files(dataset, wave=letter, suffix=suffix)[0]
    raw_labels = dta_variable_labels(member)
    labels = {
        (c[len(letter) + 1 :] if c.startswith(f"{letter}_") else c): lbl
        for c, lbl in raw_labels.items()
    }

    table = summary.reset_index(names="variable")
    table["label"] = table["variable"].map(labels).fillna("")
    table["self_completion"] = table["variable"].map(self_completion).fillna(False)
    return table[["variable", "label", "self_completion", "mean", "min", "max"]]


def write_variable_summary_md(
    path: str | Path, suffix: str = "indresp", dataset: str = "ukhls", label_wave: int | None = None
) -> Path:
    """Write `variable_summary()` out as a markdown table for browsing/deciding which variables to model."""
    table = variable_summary(suffix, dataset, label_wave)
    lines = [
        f"# Variables de `{suffix}` presentes en las 15 olas de {dataset.upper()}\n",
        f"{len(table)} variables mantienen el mismo nombre en las 15 olas "
        "(el resto son modulos rotativos que no aparecen en todas). Tasa de "
        "respuesta = % de valores validos (no missing/refusal/dont-know) por "
        "ola, resumida en media/min/max a traves de las 15 olas. Solo se "
        "listan variables numericas (las de texto libre quedan afuera). "
        "La columna **Autocompletado** marca las variables que vienen del "
        "cuestionario de autocompletado (seccion privada sobre sentimientos, "
        "satisfaccion y salud mental que no todos completan: entrevistas por "
        "proxy nunca la tienen, y algunos respondentes la rechazan) en vez de "
        "la entrevista principal - su tasa de respuesta mas baja no es azar, "
        "es estructural. Ordenado de mayor a menor tasa media de respuesta.\n",
        "| Variable | Descripcion | Autocompletado | Resp. media % | Resp. min % | Resp. max % |",
        "|---|---|---|---|---|---|",
    ]
    for row in table.itertuples(index=False):
        label = row.label.replace("|", "/").strip()
        flag = "si" if row.self_completion else ""
        lines.append(
            f"| `{row.variable}` | {label} | {flag} | {row.mean:.1f} | {row.min:.1f} | {row.max:.1f} |"
        )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def panel_retention(
    suffix: str = "indresp", dataset: str = "ukhls"
) -> tuple[pd.Series, dict[int, set]]:
    """Distribution of how many waves each pidp (person) is observed in.

    Returns (counts_by_n_waves, pidp_sets_by_wave).
    """
    pidp_by_wave: dict[int, set] = {}
    for wnum, (letter, _years) in UKHLS_WAVES.items():
        member = list_wave_files(dataset, wave=letter, suffix=suffix)[0]
        df = read_dta(member, columns=["pidp"], convert_categoricals=False)
        pidp_by_wave[wnum] = set(df["pidp"])

    all_pidp = set().union(*pidp_by_wave.values())
    n_waves = pd.Series({p: sum(p in s for s in pidp_by_wave.values()) for p in all_pidp})
    return n_waves.value_counts().sort_index(), pidp_by_wave
