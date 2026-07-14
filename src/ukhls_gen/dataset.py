# Turn the pandas panel (preprocessing.build_panel output) into split,
# standardized, encoded PyTorch tensors ready for the CVAE.
#
# Nominal variables with no meaningful numeric order (economic activity,
# marital status, urban/rural, sex, ethnicity, region, education) are
# categorical - cross-entropy loss, embedding lookup, with an explicit
# "missing" class (same convention as preprocessing.build_sequences).
# Ordinal/count/money variables (income, household size, number of
# children, GHQ score, life satisfaction, subjective financial situation,
# age) are continuous - standardized with train-set statistics and
# reconstructed with MSE; missing values are imputed at the train mean
# (0 after standardization) for the model input, but excluded from the
# reconstruction loss via a mask.

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ukhls_gen.paths import PROCESSED_DIR
from ukhls_gen.waves import UKHLS_WAVES

MISSING_CODE = -999  # sentinel for categorical "missing", same as preprocessing.build_sequences


@dataclass
class PanelSpec:
    """Which of panel_v1's variables are continuous vs categorical."""

    dynamic_continuous: list[str] = field(
        default_factory=lambda: [
            "fimnnet_dv",
            "fimnlabnet_dv",
            "nchild_dv",
            "hhsize",
            "finnow",
            "scghq1_dv",
            "sclfsato",
        ]
    )
    dynamic_categorical: list[str] = field(
        default_factory=lambda: ["jbstat", "health", "mastat_dv", "urban_dv"]
    )
    condition_continuous: list[str] = field(default_factory=lambda: ["age_dv"])
    condition_categorical: list[str] = field(
        default_factory=lambda: ["sex_dv", "ethn_dv", "hiqual_dv", "gor_dv"]
    )

    @property
    def all_categorical(self) -> list[str]:
        return self.dynamic_categorical + self.condition_categorical


def make_splits(
    pidp_ids: list[int], val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42
) -> dict[str, list[int]]:
    """Shuffle and split pidp into train/val/test, by person (not by row)."""
    ids = np.array(sorted(pidp_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_val = round(n * val_frac)
    n_test = round(n * test_frac)
    n_train = n - n_val - n_test
    return {
        "train": ids[:n_train].tolist(),
        "val": ids[n_train : n_train + n_val].tolist(),
        "test": ids[n_train + n_val :].tolist(),
    }


def save_splits(splits: dict[str, list[int]], name: str) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DIR / f"{name}_splits.json", "w") as f:
        json.dump(splits, f)


def load_splits(name: str) -> dict[str, list[int]]:
    with open(PROCESSED_DIR / f"{name}_splits.json") as f:
        return json.load(f)


def _codebook_for(series: pd.Series) -> dict[int, int]:
    """Map a categorical variable's raw codes (+ a missing sentinel) to contiguous indices, 0 = missing."""
    codes = series.fillna(MISSING_CODE).astype(int)
    unique_codes = sorted(set(codes.unique()) | {MISSING_CODE})
    return {code: i for i, code in enumerate(unique_codes)}


def build_codebooks(
    dynamic: pd.DataFrame, conditions: pd.DataFrame, spec: PanelSpec
) -> dict[str, dict[int, int]]:
    codebooks = {var: _codebook_for(dynamic[var]) for var in spec.dynamic_categorical}
    codebooks.update({var: _codebook_for(conditions[var]) for var in spec.condition_categorical})
    return codebooks


def cardinalities(spec: PanelSpec, codebooks: dict[str, dict[int, int]]) -> dict[str, int]:
    return {var: len(codebooks[var]) for var in spec.all_categorical}


def fit_standardization(
    dynamic: pd.DataFrame, conditions: pd.DataFrame, spec: PanelSpec, train_pidp: list[int]
) -> dict[str, tuple[float, float]]:
    """Mean/std per continuous variable, computed on the train split only (avoids leakage)."""
    stats: dict[str, tuple[float, float]] = {}
    train_dynamic = dynamic[dynamic["pidp"].isin(train_pidp)]
    for var in spec.dynamic_continuous:
        vals = train_dynamic[var].dropna().astype(float)
        std = vals.std()
        stats[var] = (float(vals.mean()), float(std) if std > 0 else 1.0)

    train_conditions = conditions.loc[conditions.index.isin(train_pidp)]
    for var in spec.condition_continuous:
        vals = train_conditions[var].dropna().astype(float)
        std = vals.std()
        stats[var] = (float(vals.mean()), float(std) if std > 0 else 1.0)
    return stats


@dataclass
class SplitTensors:
    pidp: torch.Tensor  # (N,)
    x_cont: torch.Tensor  # (N, T, n_cont) float32, standardized, missing imputed at 0
    x_cont_mask: torch.Tensor  # (N, T, n_cont) bool, True = observed
    x_cat: torch.Tensor  # (N, T, n_cat) long, class indices incl. "missing"
    c_cont: torch.Tensor  # (N, n_cond_cont) float32
    c_cat: torch.Tensor  # (N, n_cond_cat) long


def _pivot(df: pd.DataFrame, var: str, pidp_ids: list[int], waves: list[int]) -> pd.DataFrame:
    wide = df.pivot(index="pidp", columns="wave", values=var)
    return wide.reindex(index=pidp_ids, columns=waves)


def encode_split(
    dynamic: pd.DataFrame,
    conditions: pd.DataFrame,
    spec: PanelSpec,
    codebooks: dict[str, dict[int, int]],
    stats: dict[str, tuple[float, float]],
    pidp_ids: list[int],
) -> SplitTensors:
    waves = sorted(UKHLS_WAVES.keys())
    pidp_ids = sorted(pidp_ids)
    n, t = len(pidp_ids), len(waves)
    sub = dynamic[dynamic["pidp"].isin(pidp_ids)]

    cont_arrays, mask_arrays = [], []
    for var in spec.dynamic_continuous:
        wide = _pivot(sub, var, pidp_ids, waves)
        mean, std = stats[var]
        mask_arrays.append(wide.notna().to_numpy())
        cont_arrays.append(((wide - mean) / std).fillna(0.0).to_numpy(dtype=np.float32))
    x_cont = np.stack(cont_arrays, axis=-1) if cont_arrays else np.zeros((n, t, 0), np.float32)
    x_cont_mask = np.stack(mask_arrays, axis=-1) if mask_arrays else np.zeros((n, t, 0), bool)

    cat_arrays = []
    for var in spec.dynamic_categorical:
        wide = _pivot(sub, var, pidp_ids, waves)
        filled = wide.fillna(MISSING_CODE).astype(int)
        mapped = filled.replace(codebooks[var])
        cat_arrays.append(mapped.to_numpy(dtype=np.int64))
    x_cat = np.stack(cat_arrays, axis=-1) if cat_arrays else np.zeros((n, t, 0), np.int64)

    cond_sub = conditions.reindex(pidp_ids)
    c_cont_cols = []
    for var in spec.condition_continuous:
        mean, std = stats[var]
        c_cont_cols.append(((cond_sub[var] - mean) / std).fillna(0.0).to_numpy(dtype=np.float32))
    c_cont = np.stack(c_cont_cols, axis=-1) if c_cont_cols else np.zeros((n, 0), np.float32)

    c_cat_cols = []
    for var in spec.condition_categorical:
        filled = cond_sub[var].fillna(MISSING_CODE).astype(int)
        mapped = filled.replace(codebooks[var])
        c_cat_cols.append(mapped.to_numpy(dtype=np.int64))
    c_cat = np.stack(c_cat_cols, axis=-1) if c_cat_cols else np.zeros((n, 0), np.int64)

    return SplitTensors(
        pidp=torch.tensor(pidp_ids, dtype=torch.long),
        x_cont=torch.from_numpy(x_cont),
        x_cont_mask=torch.from_numpy(x_cont_mask),
        x_cat=torch.from_numpy(x_cat),
        c_cont=torch.from_numpy(c_cont),
        c_cat=torch.from_numpy(c_cat),
    )


class PanelDataset(Dataset):
    def __init__(self, tensors: SplitTensors):
        self.tensors = tensors

    def __len__(self) -> int:
        return self.tensors.pidp.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        t = self.tensors
        return {
            "x_cont": t.x_cont[idx],
            "x_cont_mask": t.x_cont_mask[idx],
            "x_cat": t.x_cat[idx],
            "c_cont": t.c_cont[idx],
            "c_cat": t.c_cat[idx],
        }


@dataclass
class PreparedPanel:
    datasets: dict[str, PanelDataset]
    splits: dict[str, list[int]]
    spec: PanelSpec
    codebooks: dict[str, dict[int, int]]
    cardinalities: dict[str, int]
    stats: dict[str, tuple[float, float]]


def prepare_datasets(
    dynamic: pd.DataFrame,
    conditions: pd.DataFrame,
    spec: PanelSpec | None = None,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
    name: str = "panel_v1",
) -> PreparedPanel:
    """End-to-end: split by person, fit codebooks/standardization on train, encode all splits."""
    spec = spec or PanelSpec()
    splits = make_splits(conditions.index.tolist(), val_frac, test_frac, seed)
    save_splits(splits, name)

    codebooks = build_codebooks(dynamic, conditions, spec)
    stats = fit_standardization(dynamic, conditions, spec, splits["train"])

    datasets = {
        split_name: PanelDataset(encode_split(dynamic, conditions, spec, codebooks, stats, ids))
        for split_name, ids in splits.items()
    }
    return PreparedPanel(
        datasets=datasets,
        splits=splits,
        spec=spec,
        codebooks=codebooks,
        cardinalities=cardinalities(spec, codebooks),
        stats=stats,
    )
