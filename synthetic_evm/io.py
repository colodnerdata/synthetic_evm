"""CSV export helpers for the public synthetic EVM tables."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

from .generator import PUBLIC_TABLES

OUTPUT_ORDER = PUBLIC_TABLES


def export_csvs(
    data: Mapping[str, pd.DataFrame],
    out_dir: str | Path,
    prefix: str = "",
) -> dict[str, Path]:
    """Write the public tables to CSV and return their paths.

    Parameters
    ----------
    data : Mapping
        Tables from ``generate_portfolio``.
    out_dir : str or pathlib.Path
        Directory to write into; created if missing.
    prefix : str
        Text put in front of each file name.

    Returns
    -------
    dict of str to pathlib.Path
        Path of each written table, in ``OUTPUT_ORDER``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    for name in OUTPUT_ORDER:
        path = out / f"{prefix}{name}.csv"
        data[name].to_csv(path, index=False, float_format="%.2f")
        written[name] = path
    return written
