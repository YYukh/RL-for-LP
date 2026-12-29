from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import warnings
import json
import pytest

import features
from lp_env import LPEnv
from markets import SavedMarkets, HistoricalMarkets, FIELDS
from experiment import evaluate_benchmark


def sample(rows=400):
    rng = np.random.default_rng(42)
    values = np.column_stack([2000 * np.exp(rng.normal(0, .01, rows).cumsum()),
                              rng.uniform(1e17, 1e18, rows), rng.uniform(100, 1000, rows), rng.uniform(1, 10, rows)])
    return values, pd.date_range('2025-01-01', periods=rows, freq='h', tz='UTC')


def test_indicators_match_formulas_are_causal_and_keep_missing_rows():
    values, dates = sample()
    matrix, names = features.calculate(values, dates, return_names=True)
    r = np.r_[np.nan, np.diff(np.log(values[:, 0]))]
    np.testing.assert_allclose(matrix[:, names.index('volatility:variance')],
                               pd.Series(r * r).rolling(24).sum(), rtol=1e-6, equal_nan=True)
    # Pair-wise lag correlation uses n-1 pairs including the preceding return.
    expected = pd.Series(r).rolling(23).corr(pd.Series(r).shift())
    np.testing.assert_allclose(matrix[:, names.index('price:autocorrelation')], expected, atol=1e-6, equal_nan=True)
    p = values[:, 0]
    expected = np.log(pd.Series(p).rolling(24).max() / pd.Series(p).rolling(24).min())
    np.testing.assert_allclose(matrix[:, names.index('volatility:close_range')], expected, atol=1e-7, equal_nan=True)
    altered = values.copy(); altered[250:] *= 10
    np.testing.assert_allclose(features.calculate(altered, dates)[:250], matrix[:250], equal_nan=True)
    gapped = dates + pd.to_timedelta(np.where(np.arange(len(dates)) < 100, 0, 9), unit='h')
    non_time = [i for i, name in enumerate(names) if not name.startswith('time:')]
    np.testing.assert_allclose(features.calculate(values, gapped)[:, non_time], matrix[:, non_time], equal_nan=True)
    assert len(matrix) == len(values)
    flat = np.ones((400, 4))
    f = features.calculate(flat, dates)
    assert f[-1, names.index('price:rsi')] == 50
    assert f[-1, names.index('pool:liquidity_z')] == 0
    assert np.isnan(f[-1, names.index('economic:fees_per_variance')])


def test_preparation_is_reusable_and_scales_only_selected_paths(tmp_path, monkeypatch):
    values, dates = sample()
    values[100:200, 1] = 1e-41
    folder = tmp_path / 'input'; (folder / 'trajectories').mkdir(parents=True)
    frame = pd.DataFrame(values, columns=FIELDS).assign(timestamp=dates)
    with pq.ParquetWriter(folder / 'trajectories/00000.parquet', pa.Table.from_pandas(frame.assign(path=0), preserve_index=False).schema) as writer:
        for path in range(3):
            table = frame.copy()
            table['price'] *= path + 1
            writer.write_table(pa.Table.from_pandas(table.assign(path=path), preserve_index=False), row_group_size=len(frame))
    history = frame.iloc[1:].assign(interval_start=dates[:-1], open=values[:-1, 0], source_pool='E1', split='train')
    ctx = dict(folder=folder, plan=pd.DataFrame(dict(path=range(3), tvl=[1e7] * 3, is_stress=False)),
               pool=pd.Series(dict(decimals0=18, decimals1=6, fee_bps=100)), history=history,
               entries=[dict(code='E1', tvl_usd=1e7)], source=dict(generate={'key': 'gen'}, prepare={'key': 'history'}),
               settings=dict(dataset_steps=399, shard_paths=1000))
    cache = tmp_path / 'features'
    features.prepare(ctx, cache, workers=2)
    saved_files = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in (cache / 'synthetic').glob('*')
                   if p.suffix in ('.parquet', '.npz')}
    # Adopt already completed files from the previous, numerically identical implementation.
    manifest_file = cache / 'synthetic/manifest.json'
    manifest = json.loads(manifest_file.read_text())
    manifest['identity'] = features.LEGACY_DEFAULT_ID
    manifest_file.write_text(json.dumps(manifest))
    monkeypatch.setattr(features, '_write_shard', lambda *args: (_ for _ in ()).throw(AssertionError('Cache missed')))
    features.prepare(ctx, cache)
    assert saved_files == {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in (cache / 'synthetic').glob('*')
                           if p.suffix in ('.parquet', '.npz')}
    with pytest.raises(AssertionError, match='Cache missed'):
        features.prepare(ctx, cache, workers=1, use_cache=False)
    shared = features.FeaturedMarkets(SavedMarkets(ctx, paths=3), cache)
    matrices = [shared.features(i) for i in range(3)]
    with monkeypatch.context() as guard:
        guard.setattr(shared.reader, 'read', lambda *args: (_ for _ in ()).throw(AssertionError('Features reread')))
        guard.setattr(shared.base, '_load', lambda *args: (_ for _ in ()).throw(AssertionError('Market reread')))
        for i in [0, 2, 1, 0]:
            assert shared.features(i) is matrices[i]
            assert len(shared.get(i)) == len(shared.dates(i)) == 400
    assert 0 < shared.memory_bytes <= shared.memory_limit
    shared.close()
    base = SavedMarkets(ctx, paths=1)
    data = features.FeaturedMarkets(base, cache)
    raw, names = features.calculate(base.get(0), base.dates(0), return_names=True)
    raw = np.column_stack(list(features.storage_columns(raw, names).values()))
    means = np.divide(np.nansum(raw, axis=0, dtype=float), np.isfinite(raw).sum(axis=0))
    np.testing.assert_allclose(data.scaler['mean'], means)
    real = features.FeaturedMarkets(HistoricalMarkets(ctx), cache, scaler=data.scaler)
    monkeypatch.setattr(features, 'calculate', lambda *args, **kw: (_ for _ in ()).throw(AssertionError('Indicators recomputed during stepping')))
    env = LPEnv(real, ctx['pool'], decision_every=4)
    observation, _ = env.reset(options={'path': 0})
    assert observation.shape == (106,) and np.isfinite(observation).all()
    assert not set(real.feature_names) & features.EXCLUDED_MARKET
    assert 'gamma_loss_proxy' not in env.observation_names
    assert np.isnan(real.features(0)[0, real.feature_names.index('pool:liquidity')])
    env.step(5)
    while not env.finished:
        observation, _, _, _, _ = env.step(0)
        assert np.isfinite(observation).all()
    assert env.resets == 0 and env.opening_tau == 80
    data.close()


def test_passive_controls_have_no_resets_and_hodl_has_no_fees():
    values, dates = sample()
    history = pd.DataFrame(values[1:], columns=FIELDS).assign(timestamp=dates[1:], interval_start=dates[:-1],
                                                            open=values[:-1, 0], source_pool='E1')
    pool = pd.Series(dict(decimals0=18, decimals1=6, fee_bps=500))
    real = HistoricalMarkets(dict(history=history, pool=pool, entries=[dict(code='E1', tvl_usd=1e7)]))
    common = dict(initial_balance=1e6, decision_every=24, event_limit=2)
    metrics, equity = evaluate_benchmark(real, pool, common, 'hodl')
    expected = .5e6 + .5e6 * (1 - .0005) * real.get(0)[:, 0] / real.get(0)[0, 0]
    expected[0] = 1e6
    np.testing.assert_allclose(equity.net_balance, expected)
    assert metrics.accumulated_fees.iloc[0] == 0
    metrics, equity = evaluate_benchmark(real, pool, common, 'buy_and_hold')
    np.testing.assert_allclose(equity.net_balance, 2 * expected - 1e6)
    assert metrics.resets.iloc[0] == 0
    assert metrics.accumulated_fees.iloc[0] == 0


def test_tiny_positive_liquidity_preserves_large_ratios_and_local_windows():
    values, dates = sample()
    values[100:200, 1] = np.linspace(1e-41, 2e-41, 100)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        matrix, names = features.calculate(values, dates, return_names=True)
        stored = features.storage_columns(matrix, names)
    for name in ['pool:volume_per_liquidity', 'pool:fees_per_liquidity', 'pool:liquidity_change']:
        assert stored[name].dtype == np.float64
        assert np.nanmax(np.abs(stored[name])) > np.finfo(np.float32).max
        np.testing.assert_array_equal(stored[name], matrix[:, names.index(name)])
    np.testing.assert_allclose(stored['pool:volume_per_liquidity'][100:200], values[100:200, 2] / values[100:200, 1])
    for i in [125, 150, 195]:
        window = values[i - 23:i + 1, 1]
        expected = (values[i, 1] - window.mean()) / window.std()
        np.testing.assert_allclose(matrix[i, names.index('pool:liquidity_z')], expected, rtol=1e-12)
    a = np.r_[1e20, np.full(50, 1e-40)]
    np.testing.assert_allclose(features.rolling(a, 24)[24:], 24e-40, rtol=1e-12, atol=0.)
