"""CSV files that open correctly in Excel, including Swedish Excel."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path

Cell = str | float | int | None


def format_number(value: float | None, decimals: int = 2, decimal_point: str = ".") -> str:
    if value is None:
        return ""
    return f"{value:.{decimals}f}".replace(".", decimal_point)


def write_csv(
    path: str | Path,
    header: Sequence[str],
    rows: Iterable[Sequence[Cell]],
    decimal_point: str = ".",
    decimals: int = 2,
) -> None:
    """Numbers use ``decimal_point``. With a decimal comma the separator is ';' (what
    Excel expects in e.g. Swedish locales), else ','. UTF-8 with BOM so Excel reads åäö."""
    delimiter = ";" if decimal_point == "," else ","
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=delimiter)
        writer.writerow(header)
        for row in rows:
            writer.writerow(
                format_number(c, decimals, decimal_point) if isinstance(c, float) else c
                for c in row
            )
