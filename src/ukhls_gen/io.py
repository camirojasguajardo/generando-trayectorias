# Read UKHLS/BHPS .dta files straight out of the raw zip, without extracting
# the whole ~900MB archive to disk.

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

from ukhls_gen.paths import RAW_ZIP

STATA_ROOT = "UKDA-6614-stata/stata/stata14_se"


def list_wave_files(
    dataset: str = "ukhls", wave: str | None = None, suffix: str | None = None
) -> list[str]:
    """List .dta member paths inside the raw zip.

    dataset: 'ukhls' (waves 1-15) or 'bhps' (precursor study, waves a-r).
    wave: single wave-letter prefix (e.g. 'a'), or None for all waves.
    suffix: file suffix (e.g. 'indresp', 'hhresp'), or None for all files.
    """
    prefix = f"{STATA_ROOT}/{dataset}/"
    with zipfile.ZipFile(RAW_ZIP) as zf:
        names = [n for n in zf.namelist() if n.startswith(prefix) and n.endswith(".dta")]
    if wave is not None:
        names = [n for n in names if Path(n).name.startswith(f"{wave}_")]
    if suffix is not None:
        names = [n for n in names if Path(n).stem.endswith(f"_{suffix}")]
    return sorted(names)


def read_dta(member: str, **kwargs) -> pd.DataFrame:
    """Read a single .dta member from the raw zip into a DataFrame."""
    with zipfile.ZipFile(RAW_ZIP) as zf, zf.open(member) as f:
        buffer = io.BytesIO(f.read())
    return pd.read_stata(buffer, **kwargs)


def read_wave(dataset: str, wave: str, suffix: str, **kwargs) -> pd.DataFrame:
    """Read one wave's file, e.g. read_wave('ukhls', 'a', 'indresp')."""
    matches = list_wave_files(dataset=dataset, wave=wave, suffix=suffix)
    if not matches:
        raise FileNotFoundError(
            f"No file found for dataset={dataset!r} wave={wave!r} suffix={suffix!r}"
        )
    return read_dta(matches[0], **kwargs)


def dta_variable_labels(member: str) -> dict[str, str]:
    """Column name -> human-readable description, without materializing any rows."""
    with zipfile.ZipFile(RAW_ZIP) as zf, zf.open(member) as f:
        buffer = io.BytesIO(f.read())
    reader = pd.read_stata(buffer, iterator=True, convert_categoricals=False)
    return dict(reader.variable_labels())


def list_dta_columns(member: str) -> list[str]:
    """List column names of a .dta member without materializing any rows."""
    return list(dta_variable_labels(member).keys())


def dta_value_labels(member: str, column: str) -> dict[int, str]:
    """Stata value-label map (numeric code -> text label) for one column, by
    reading it both raw and label-converted and pairing them up. If the
    column has no value labels attached (e.g. a plain continuous variable),
    the label-converted read is just the numbers again, so the map is a
    harmless code -> str(code) identity."""
    raw = read_dta(member, columns=[column], convert_categoricals=False)[column]
    labeled = read_dta(member, columns=[column], convert_categoricals=True)[column]
    return {code: str(label) for code, label in zip(raw, labeled) if pd.notna(code)}
