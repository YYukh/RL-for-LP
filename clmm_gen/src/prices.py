"""Annual GBM parameters and price-window features."""

import numpy as np

MINUTES_PER_YEAR = 365 * 24 * 60


def estimate_gbm_returns(returns, step_minutes=60):
    returns = np.asarray(returns, dtype=float)
    if len(returns) < 2 or not np.isfinite(returns).all():
        raise ValueError('At least two finite consecutive-hour log returns are required.')
    periods = MINUTES_PER_YEAR / step_minutes
    variance = returns.var() * periods
    return dict(sigma=np.sqrt(variance), drift=returns.mean() * periods + variance / 2)


def price_features(prices):
    p = np.asarray(prices)
    r = np.diff(np.log(p))
    variance, mean = r.var(), r.mean()
    return {'volatility': np.sqrt(variance), 'variance': variance, 'log_drift': mean,
            'gbm_drift': mean + variance / 2,
            'return': p[-1] / p[0] - 1, 'max_drawdown': 1 - np.min(p / np.maximum.accumulate(p)),
            'price_range': p.max() / p.min() - 1}

