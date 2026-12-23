"""Unit tests for the 10-factor library, preprocessing, and factor validation analytics."""

import numpy as np

from quantfactor.data.simulator import generate_market_dataset
from quantfactor.factors.analytics import (
    compute_factor_analytics,
    compute_factor_correlation,
    compute_factor_returns,
)
from quantfactor.factors.library import FACTOR_CATALOG, FactorEngine
from quantfactor.factors.preprocessing import (
    mad_clip,
    normalize_cross_section,
    sector_neutralize,
    winsorize,
)
from quantfactor.types import FACTOR_STYLES


def test_preprocessing_methods():
    raw = np.array([-100.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 500.0])
    w = winsorize(raw, 0.1, 0.9)
    assert np.min(w) > -100.0 and np.max(w) < 500.0

    m = mad_clip(raw, n_mad=3.0)
    assert np.max(m) < 50.0

    z = normalize_cross_section(raw, method="zscore")
    assert abs(np.mean(z)) < 1e-9
    assert abs(np.std(z) - 1.0) < 1e-6

    r = normalize_cross_section(raw, method="rank")
    assert np.isclose(np.min(r), -1.0) and np.isclose(np.max(r), 1.0)

    mm = normalize_cross_section(raw, method="minmax")
    assert np.isclose(np.min(mm), -1.0) and np.isclose(np.max(mm), 1.0)


def test_sector_neutralization():
    scores = np.array([1.0, 2.0, 3.0, 10.0, 12.0, 14.0])
    sectors = ["Tech", "Tech", "Tech", "Fin", "Fin", "Fin"]
    sn = sector_neutralize(scores, sectors)
    assert abs(np.mean(sn[:3])) < 1e-9
    assert abs(np.mean(sn[3:])) < 1e-9


def test_all_10_factors_and_analytics():
    assert len(FACTOR_STYLES) == 10
    assert set(FACTOR_CATALOG.keys()) == set(FACTOR_STYLES)

    ds = generate_market_dataset(n_assets=40, n_periods=60, seed=11)
    engine = FactorEngine(sector_neutral=True)
    scores = engine.compute_scores(ds)
    assert set(scores.keys()) == set(FACTOR_STYLES)
    for panel in scores.values():
        assert panel.shape == (60, 40)
        assert np.all(np.isfinite(panel))

    garp = engine.compute_garp_score(ds)
    assert garp.shape == (60, 40)

    dupont = engine.compute_dupont_decomposition(ds, t=-1)
    assert len(dupont) == 40

    analytics = compute_factor_analytics(ds, scores)
    assert len(analytics) == 10
    for s in analytics.values():
        assert -1.0 <= s["ic_mean"] <= 1.0
        assert 0.0 <= s["hit_rate"] <= 1.0

    ls = compute_factor_returns(scores, ds.returns)
    names, corr = compute_factor_correlation(ls)
    assert corr.shape == (10, 10)
    assert np.allclose(np.diag(corr), 1.0, atol=1e-6)
