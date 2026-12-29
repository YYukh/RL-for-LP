from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import pandas as pd
import pytest
from markets import HistoricalMarkets, HISTORY_END
from experiment import path_metrics


def history_context():
    dates = pd.to_datetime(['2025-01-01 01:00Z', '2025-01-01 02:00Z',
                           '2025-01-01 04:00Z', '2025-01-01 01:00Z'])
    h = pd.DataFrame(dict(timestamp=dates, interval_start=dates - pd.Timedelta(hours=1),
        source_pool=['E1', 'E1', 'E1', 'E2'], price=2000., open=2000., liquidity=1e18, volume=100., fees=.01))
    return dict(history=h, pool=pd.Series(dict(fee_bps=100, decimals0=18, decimals1=6)),
                entries=[dict(code='E1', tvl_usd=1e7), dict(code='E2', tvl_usd=2e7)])


def test_one_history_per_pool_keeps_gaps_without_restarts():
    m = HistoricalMarkets(history_context())
    assert m.sources.tolist() == ['E1', 'E2']
    assert m.lengths.tolist() == [3, 1]
    assert m.tvls.tolist() == [1e7, 2e7]
    assert (m.dates(0)[-1] - m.dates(0)[-2]).total_seconds() == 7200
    assert all(f.timestamp.lt(HISTORY_END).all() for f in m.frames)


def test_reject_2026():
    c = history_context()
    c['history'].loc[0, 'timestamp'] = HISTORY_END
    with pytest.raises(ValueError, match='2026'):
        HistoricalMarkets(c)


def test_native_frequency_cvar_and_annual_sharpe():
    r = np.linspace(-.03, .04, 100)
    nav = 1e6 * np.r_[1., np.cumprod(1 + r)]
    hour = path_metrics(nav, pd.date_range('2025-01-01', periods=len(nav), freq='h'), 1e6)
    minute = path_metrics(nav, pd.date_range('2025-01-01', periods=len(nav), freq='min'), 1e6)
    expected = (-r[0] - r[1] - .5 * r[2]) / 2.5
    np.testing.assert_allclose(hour['cvar_975'], expected)
    assert minute['cvar_975'] == hour['cvar_975']
    np.testing.assert_allclose(minute['sharpe'], hour['sharpe'] * np.sqrt(60))
    expected_sharpe = r.mean() / r.std(ddof=1) * np.sqrt(8760)
    np.testing.assert_allclose(hour['sharpe'], expected_sharpe)
    dates = pd.date_range('2025-01-01', periods=len(nav), freq='h').as_unit('us')
    microseconds = path_metrics(nav, dates, 1e6)
    assert microseconds['step_seconds'] == 3600
    np.testing.assert_allclose(microseconds['sharpe'], hour['sharpe'])
    gapped = dates + pd.to_timedelta(np.r_[np.zeros(50), np.ones(len(dates) - 50)], unit='h')
    np.testing.assert_allclose(path_metrics(nav, gapped, 1e6)['sharpe'], hour['sharpe'])
