"""Cross-sectional outlier treatment, standardization, normalization, and sector neutralization."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def winsorize(values: np.ndarray, lower_pct: float = 0.025, upper_pct: float = 0.975) -> np.ndarray:
    """Winsorize a 1D cross-sectional array at given quantile bounds."""
    arr = np.asarray(values, dtype=float).copy()
    valid = np.isfinite(arr)
    if np.sum(valid) < 3:
        return np.nan_to_num(arr, nan=0.0)
    lo = float(np.quantile(arr[valid], lower_pct))
    hi = float(np.quantile(arr[valid], upper_pct))
    arr[valid] = np.clip(arr[valid], lo, hi)
    med = float(np.median(arr[valid]))
    arr[~valid] = med
    return arr


def mad_clip(values: np.ndarray, n_mad: float = 3.5) -> np.ndarray:
    """Robust Median Absolute Deviation (MAD) outlier clipping."""
    arr = np.asarray(values, dtype=float).copy()
    valid = np.isfinite(arr)
    if np.sum(valid) < 3:
        return np.nan_to_num(arr, nan=0.0)
    med = float(np.median(arr[valid]))
    mad = float(np.median(np.abs(arr[valid] - med)))
    scale = 1.4826 * mad
    if scale > 1e-12:
        arr[valid] = np.clip(arr[valid], med - n_mad * scale, med + n_mad * scale)
    arr[~valid] = med
    return arr


def normalize_cross_section(
    values: np.ndarray,
    method: str = "zscore",
    winsor_pct: float = 0.025,
    use_mad: bool = False,
) -> np.ndarray:
    """Apply outlier handling and cross-sectional standardization/normalization.

    Supported methods:
        - "zscore": Zero-mean, unit-variance standardization.
        - "rank": Percentile rank mapped symmetrically to [-1, 1].
        - "minmax": Min-max scaling mapped to [-1, 1].
    """
    cleaned = mad_clip(values) if use_mad else winsorize(values, winsor_pct, 1.0 - winsor_pct)

    if method == "zscore":
        std = float(np.std(cleaned))
        if std < 1e-12:
            return np.zeros_like(cleaned)
        return (cleaned - float(np.mean(cleaned))) / std

    if method == "rank":
        n = len(cleaned)
        if n <= 1:
            return np.zeros_like(cleaned)
        order = np.argsort(cleaned, kind="mergesort")
        ranks = np.empty(n, dtype=float)
        ranks[order] = np.linspace(-1.0, 1.0, n)
        return ranks

    if method == "minmax":
        lo, hi = float(np.min(cleaned)), float(np.max(cleaned))
        if hi - lo < 1e-12:
            return np.zeros_like(cleaned)
        return 2.0 * (cleaned - lo) / (hi - lo) - 1.0

    raise ValueError(f"Unsupported normalization method: {method}")


def sector_neutralize(scores: np.ndarray, sectors: Sequence[str]) -> np.ndarray:
    """Demean and re-standardize cross-sectional scores within each sector."""
    arr = np.asarray(scores, dtype=float).copy()
    out = np.zeros_like(arr)
    unique_sectors = set(sectors)
    sec_arr = np.asarray(list(sectors))
    for sec in unique_sectors:
        mask = sec_arr == sec
        sub = arr[mask]
        if sub.size <= 1:
            out[mask] = 0.0
        else:
            std = float(np.std(sub))
            out[mask] = (sub - float(np.mean(sub))) / (std if std > 1e-12 else 1.0)
    return out
