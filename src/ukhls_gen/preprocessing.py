# Building the modeling cohort/sequences from the raw per-wave tables.

from __future__ import annotations

import json

import pandas as pd

from ukhls_gen.eda import panel_retention
from ukhls_gen.io import list_wave_files, read_dta
from ukhls_gen.paths import PROCESSED_DIR
from ukhls_gen.waves import UKHLS_WAVES

MISSING_CODE = -999  # sentinel: any Stata negative (non-response) code collapses here


def stable_panel_ids(
    pidp_by_wave: dict[int, set] | None = None, waves: list[int] | None = None
) -> set[int]:
    """pidp of individuals observed in every one of the given waves.

    This is the balanced panel: the fixed cohort present in all waves, with no
    gaps from attrition or refreshment-sample entry. Defaults to all 15 UKHLS
    waves. Pass a precomputed `pidp_by_wave` (from `eda.panel_retention`) to
    avoid re-scanning the raw files.
    """
    if pidp_by_wave is None:
        _, pidp_by_wave = panel_retention()
    if waves is None:
        waves = list(UKHLS_WAVES.keys())
    return set.intersection(*(pidp_by_wave[w] for w in waves))


def self_completion_coverage(
    pidp_ids: set[int] | None = None,
    indicator_variable: str = "scghq1_dv",
    suffix: str = "indresp",
    dataset: str = "ukhls",
) -> pd.DataFrame:
    """% of the given cohort (default: the stable panel) that actually
    answered the self-completion questionnaire, per wave.

    UKHLS's self-completion section (feelings, life satisfaction, mental
    health/GHQ) is answered separately from the main interview and isn't
    universal. This measures actual response to a representative
    self-completion variable (`scghq1_dv` by default) directly, rather than
    the `scflag_dv` "did self-completion" flag - that flag is a clean proxy
    only in the earliest waves; from around wave 5-6 it stops tracking real
    response as fieldwork mode shifted (see `eda.self_completion_dependency`),
    so reading it wave-by-wave would understate coverage in later waves.
    """
    if pidp_ids is None:
        pidp_ids = stable_panel_ids()

    rows = []
    for wnum, (letter, years) in UKHLS_WAVES.items():
        member = list_wave_files(dataset, wave=letter, suffix=suffix)[0]
        col = f"{letter}_{indicator_variable}"
        df = read_dta(member, columns=["pidp", col], convert_categoricals=False)
        df = df[df["pidp"].isin(pidp_ids)]
        valid = (df[col] >= 0).sum()
        rows.append(
            {
                "wave": wnum,
                "years": years,
                "n": len(df),
                "pct_self_completion": round(100 * valid / len(df), 1),
            }
        )
    return pd.DataFrame(rows)


def build_sequences(
    variable: str,
    pidp_ids: set[int] | None = None,
    suffix: str = "indresp",
    dataset: str = "ukhls",
) -> tuple[pd.DataFrame, dict[int, str]]:
    """Build a (pidp x wave) matrix of contiguous integer-coded states for `variable`.

    Restricted to `pidp_ids` (default: the stable/balanced panel from
    `stable_panel_ids()`). Stata's negative non-response codes (missing,
    refusal, don't know, ...) are collapsed into a single explicit "missing"
    state rather than dropping those rows, so a handful of unanswered cells
    doesn't shrink the cohort.

    Returns (sequences, codebook): `sequences` has one row per pidp and one
    integer column per wave number holding the state index; `codebook` maps
    state index -> human-readable label (union of the raw value labels seen
    across all waves).
    """
    if pidp_ids is None:
        pidp_ids = stable_panel_ids()

    long_frames = []
    labels_by_code: dict[int, str] = {}
    for wnum, (letter, _years) in UKHLS_WAVES.items():
        member = list_wave_files(dataset, wave=letter, suffix=suffix)[0]
        col = f"{letter}_{variable}"
        raw = read_dta(member, columns=["pidp", col], convert_categoricals=False)
        labeled = read_dta(member, columns=["pidp", col], convert_categoricals=True)
        for code, label in zip(raw[col], labeled[col]):
            code = int(code)
            if code not in labels_by_code:
                labels_by_code[code] = str(label).strip()

        wave_df = raw[raw["pidp"].isin(pidp_ids)][["pidp", col]].copy()
        wave_df.columns = ["pidp", "raw_code"]
        wave_df["raw_code"] = wave_df["raw_code"].astype(int)
        wave_df["wave"] = wnum
        long_frames.append(wave_df)

    long_df = pd.concat(long_frames, ignore_index=True)
    long_df.loc[long_df["raw_code"] < 0, "raw_code"] = MISSING_CODE
    labels_by_code[MISSING_CODE] = "missing/non-response"

    codes_present = sorted(long_df["raw_code"].unique())
    code_to_state = {code: i for i, code in enumerate(codes_present)}
    long_df["state"] = long_df["raw_code"].map(code_to_state)

    sequences = long_df.pivot(index="pidp", columns="wave", values="state")
    sequences = sequences.reindex(columns=sorted(UKHLS_WAVES.keys()))

    codebook = {code_to_state[code]: labels_by_code[code] for code in codes_present}
    return sequences, codebook


def save_sequences(sequences: pd.DataFrame, codebook: dict[int, str], name: str) -> None:
    """Persist a sequence matrix + codebook to data/processed/{name}_sequences.parquet / _codebook.json."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sequences.columns = sequences.columns.astype(str)  # parquet needs string column names
    sequences.to_parquet(PROCESSED_DIR / f"{name}_sequences.parquet")
    with open(PROCESSED_DIR / f"{name}_codebook.json", "w") as f:
        json.dump(codebook, f, indent=2)


def build_panel(
    dynamic_variables: list[str],
    condition_variables: list[str],
    pidp_ids: set[int] | None = None,
    condition_wave: int = 1,
    suffix: str = "indresp",
    dataset: str = "ukhls",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a raw multi-variable panel for a mixed set of variables.

    Unlike `build_sequences()` (one categorical variable, re-encoded into
    contiguous integer states + a codebook), this keeps each variable's
    original Stata numeric value as-is and only turns negative (missing/
    refusal/don't-know) codes into NaN. The variables here mix categorical
    (`jbstat`, `mastat_dv`), ordinal (`finnow`, `scghq1_dv`) and continuous
    (`fimnnet_dv`) types, so how to encode each for a specific model
    (embeddings vs standardization, how to treat missing) is left as a
    modeling-time decision rather than baked in here.

    Returns (dynamic, conditions):
    - `dynamic`: long format, one row per (pidp, wave), one column per
      variable in `dynamic_variables`.
    - `conditions`: one row per pidp (indexed by pidp), one column per
      variable in `condition_variables`, read once from `condition_wave`
      (default: wave 1) since these are meant as fixed baseline covariates.
    """
    if pidp_ids is None:
        pidp_ids = stable_panel_ids()

    dynamic_frames = []
    for wnum, (letter, _years) in UKHLS_WAVES.items():
        cols = [f"{letter}_{v}" for v in dynamic_variables]
        member = list_wave_files(dataset, wave=letter, suffix=suffix)[0]
        wave_df = read_dta(member, columns=["pidp", *cols], convert_categoricals=False)
        wave_df = wave_df[wave_df["pidp"].isin(pidp_ids)].copy()
        wave_df = wave_df.rename(columns=dict(zip(cols, dynamic_variables)))
        wave_df[dynamic_variables] = wave_df[dynamic_variables].where(
            wave_df[dynamic_variables] >= 0
        )
        wave_df.insert(1, "wave", wnum)
        dynamic_frames.append(wave_df)

    dynamic = pd.concat(dynamic_frames, ignore_index=True)
    dynamic = dynamic.sort_values(["pidp", "wave"]).reset_index(drop=True)

    letter, _years = UKHLS_WAVES[condition_wave]
    cond_cols = [f"{letter}_{v}" for v in condition_variables]
    member = list_wave_files(dataset, wave=letter, suffix=suffix)[0]
    conditions = read_dta(member, columns=["pidp", *cond_cols], convert_categoricals=False)
    conditions = conditions[conditions["pidp"].isin(pidp_ids)].copy()
    conditions = conditions.rename(columns=dict(zip(cond_cols, condition_variables)))
    conditions[condition_variables] = conditions[condition_variables].where(
        conditions[condition_variables] >= 0
    )
    conditions = conditions.set_index("pidp")

    return dynamic, conditions


def save_panel(dynamic: pd.DataFrame, conditions: pd.DataFrame, name: str) -> None:
    """Persist a build_panel() output to data/processed/{name}_dynamic.parquet / _conditions.parquet."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    dynamic.to_parquet(PROCESSED_DIR / f"{name}_dynamic.parquet")
    conditions.to_parquet(PROCESSED_DIR / f"{name}_conditions.parquet")
