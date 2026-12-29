"""Hourly observations, OHLC-fitted intrahour bridges and author reserve formulas."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from .intrahour import fit_bridge, bridge_prices, bridge_prices_with_jumps
from .jump_diffusion import sample_jumps

from . import liquidity
from .prices import price_features


def horizon_metrics(frame, tvl, step_minutes=60):
    period = frame.iloc[1:]
    volume = period.volume.sum(skipna=False)
    liquidity = frame.liquidity.to_numpy()
    log_change = (np.abs(np.diff(np.log(liquidity))).max()
                  if len(liquidity) > 1 and np.isfinite(liquidity).all() and (liquidity > 0).all()
                  else np.nan)
    return dict(steps=len(period), total_volume=volume, tvl=tvl, volume_tvl=volume / tvl,
                daily_volume_tvl=volume / tvl / (len(period) * step_minutes / 1440),
                max_L_log_change=log_change, zero_L_fraction=np.mean(liquidity == 0))


def transition_pairs(calibration):
    rows = calibration.sort_values(['pool', 'start']).reset_index(drop=True)
    following = rows.groupby('pool').shift(-1)
    mask = rows.success & following.success.eq(True) & rows.end.eq(following.start)
    source = rows.loc[mask].copy()
    target = rows.loc[source.index + 1].copy()
    return source.reset_index(drop=True), target.reset_index(drop=True)


def initial_profile(calibration, pool, origin):
    rows = calibration.loc[calibration.success & calibration.asset.eq(pool.symbol0)
                           & calibration.end.le(origin)]
    if pool.name is not None:
        rows = rows.loc[rows.pool.eq(pool.name)]
    if rows.empty:
        raise ValueError('No calibrated initial profile available before the path starts')
    return rows.sort_values('end').iloc[-1]


class TransitionModel:
    factors = ['coarse_volatility', 'volatility', 'depth', 'return', 'max_drawdown', 'turnover']

    def __init__(self, calibration, k=5, history_order=None):
        self.history_order = calibration.attrs.get('history_order', 0) if history_order is None else history_order
        self.factors = type(self).factors + [f'turnover_lag_{i}' for i in range(1, self.history_order + 1)]
        self.calibration = calibration.dropna(subset=self.factors)
        self.source, self.target = transition_pairs(self.calibration)
        if self.source.empty:
            raise ValueError('No adjacent calibrated intervals: inspect calibration.success')
        market = self.source[self.factors].to_numpy()
        shape = np.stack(self.source['shape'])
        self.market_mean, self.market_scale = market.mean(axis=0), market.std(axis=0)
        self.market_scale[self.market_scale == 0] = 1
        self.shape_mean = shape.mean(axis=0)
        self.shape_scale = np.sqrt(np.mean((shape - self.shape_mean)**2)) or 1.
        self.tree = cKDTree(self.state(shape, market))
        self.k = min(k, len(self.source))
        self._rows = None

    def state(self, shape, market):
        scaled = (shape - self.shape_mean) / self.shape_scale / np.sqrt(401)
        market = (market - self.market_mean) / self.market_scale / np.sqrt(len(self.factors))
        return np.concatenate([scaled, market], axis=-1)

    def neighbors(self, shape, features):
        market = np.array([features[name] for name in self.factors])
        return np.atleast_1d(self.tree.query(self.state(shape, market), k=self.k)[1])

    def next(self, shape, features, rng):
        if self._rows is None:
            self._rows = self.target.to_dict('records')
        return self._rows[rng.choice(self.neighbors(shape, features))]


def turnover_history(calibration, max_lags=7):
    rows = calibration.sort_values(['pool', 'start']).copy()
    rows['turnover'] = 24 * rows.real_volume / (rows.calibration_tvl * rows.steps)
    breaks = rows.pool.ne(rows.pool.shift()) | rows.start.ne(rows.end.shift())
    groups = breaks.cumsum()
    for lag in range(1, max_lags + 1):
        rows[f'turnover_lag_{lag}'] = rows.groupby(groups).turnover.shift(lag)
    return rows


def select_history(calibration, k=5, max_lags=7):
    """Expanding train-only folds; score one-step log-turnover predictions."""
    times = pd.DatetimeIndex(calibration.end).unique().sort_values()
    if len(times) < 40:
        return 0, []
    scores = []
    for lag in range(max_lags + 1):
        fields = TransitionModel.factors + [f'turnover_lag_{i}' for i in range(1, lag + 1)]
        available, _ = transition_pairs(calibration.dropna(subset=fields))
        if 'source_pool' in calibration:
            required = set(calibration.loc[calibration.success, 'source_pool'])
            if required - set(available.source_pool):
                continue
        errors = []
        for fraction in [.5, .65, .8]:
            index = int(len(times) * fraction)
            cut, stop = times[index - 1], times[index + int(len(times) * .15) - 1]
            past = calibration.loc[calibration.end.le(cut)].dropna(subset=fields)
            validation = calibration.loc[calibration.start.ge(cut) & calibration.end.le(stop)].dropna(subset=fields)
            source, target = transition_pairs(validation)
            for (asset, fee), queries_group in source.groupby(['asset', 'fee_bps']):
                learning = past.loc[past.asset.eq(asset) & past.fee_bps.eq(fee)]
                mask = source.asset.eq(asset) & source.fee_bps.eq(fee)
                queries = source.loc[mask]
                if transition_pairs(learning)[0].empty:
                    continue
                model = TransitionModel(learning, k, history_order=lag)
                state = model.state(np.stack(queries['shape']), queries[model.factors].to_numpy())
                indices = model.tree.query(state, k=model.k)[1].reshape(len(queries), model.k)
                prediction = np.log(model.target.turnover.to_numpy()[indices]).mean(axis=1)
                errors.extend((prediction - np.log(target.loc[mask, 'turnover'].to_numpy()))**2)
        if errors:
            scores.append(dict(history_order=lag, log_rmse=float(np.sqrt(np.mean(errors)))))
    if not scores:
        return 0, []
    best = min(scores, key=lambda row: (row['log_rmse'], row['history_order']))
    return best['history_order'], scores


def path_features(paths):
    states = [price_features(p) for p in np.atleast_2d(paths)]
    result = {key: np.mean([state[key] for state in states]) for key in states[0]}
    result['volatility'] = np.sqrt(result['variance'])
    return result


def profile_depth(profile, relative_price):
    profile = liquidity.profile_domain(profile, np.max(relative_price))
    edges = np.concatenate((profile['upper'][:1], profile['lower']))
    index = np.digitize(relative_price, edges, right=True)
    return np.concatenate(([0.], profile['unit_L'], [0.]))[index] * np.sqrt(relative_price)


def fee_growth_steps(prices, fee_bps):
    """Swap fee growth per human-unit L; no protocol cut or flash fees."""
    root = np.sqrt(np.asarray(prices))
    incoming = np.maximum(np.diff(np.column_stack([1 / root, root]), axis=0), 0)
    rate = fee_bps / 1e6
    return incoming * rate / (1 - rate)


def fee_growth_metrics(frame):
    """Mean daily token1-valued growth; value each hourly increment at its close."""
    period = frame.iloc[1:]
    return {'daily_fee_growth': period.fee_growth.sum(skipna=False) * 24 / len(period)}


def pool_metrics(frame, tvl, base_tvl=None):
    """Median L at actual/base TVL and population CV of full UTC-day turnover."""
    period = frame.iloc[1:]
    days = period.volume.resample('D', closed='right', label='right').agg(['sum', 'count'])
    turnover = days.loc[days['count'].eq(24), 'sum'] / tvl
    cv = turnover.std(ddof=0) / turnover.mean() if len(turnover) > 1 and turnover.mean() > 0 else np.nan
    median = period.liquidity.median()
    return dict(median_liquidity=median, median_liquidity_base=median * (1. if base_tvl is None else base_tvl / tvl),
                daily_volume_tvl_cv=cv)


def _fit_gaussian(response, target, means, variances, candidates, tolerance):
    predictions = [weights @ response for weights in candidates]
    best_value, best_error = np.nan, np.inf
    for mu, values in zip(means, predictions):
        index = np.abs(values - target).argmin()
        error = abs(values[index] / target - 1)
        if error < best_error:
            best_value, best_error = values[index], error
        if error <= tolerance:
            return mu, variances[index], values[index], error
    for mu, values in zip(means, predictions):
        residual = values - target
        crossings = np.flatnonzero(residual[:-1] * residual[1:] < 0)
        if len(crossings):
            index = crossings[0]
            variance = brentq(lambda v: float(liquidity.gaussian_weights(mu, v) @ response / target - 1),
                              variances[index], variances[index + 1], xtol=1e-12)
            value = float(liquidity.gaussian_weights(mu, variance) @ response)
            return mu, variance, value, abs(value / target - 1)
    return 1000., np.nan, best_value, best_error


def fit_library(train, pools, window=24, width=10., tvl=20_000_000., tolerance=.05,
                bridge_steps=60, bridge_paths=16, seed=42, k=5):
    means, variances = np.arange(-3, 3.5, .5), np.linspace(.01, 10, 750)
    candidates = [liquidity.gaussian_weights(mu, variances) for mu in means]
    rng = np.random.default_rng(seed)
    records = []
    progress = tqdm(total=sum((len(frame) - 1) // window for frame in train.values()), desc='OHLC profile calibration')
    for key, market in train.items():
        capital = float(pools.loc[key].tvl_usd) if tvl is None else float(tvl)
        bucket_width = width[pools.loc[key].symbol0] if isinstance(width, dict) else width
        count = (len(market) - 1) // window
        edges = market.index[-1 - count * window::window]
        for left, right in zip(edges[:-1], edges[1:]):
            part = market.loc[left:right]
            target = part.volume.iloc[1:].sum()
            sigma, paths = fit_bridge(part, bridge_steps, bridge_paths, rng)
            basis = liquidity.profile_basis(paths.ravel(), bucket_width)
            coefficients = np.mean([liquidity.unit_fee_coefficients(p, basis[2][1], basis[2][0])
                                    for p in paths], axis=0)
            unit = liquidity.capital_liquidity(np.ones(len(coefficients)), capital, basis)[0]
            response = liquidity.profile_weights(np.eye(401), basis) @ (unit * coefficients)
            record = dict(pool=key, source_pool=pools.loc[key].get('source_pool', key),
                          asset=pools.loc[key].symbol0, start=left, end=right,
                          steps=window, real_volume=target, calibration_tvl=capital,
                          fee_bps=int(pools.loc[key].fee_bps),
                          start_price=float(part.price.iloc[0]), end_price=float(part.price.iloc[-1]),
                          success=False, status='zero_volume' if target == 0 else 'fit_failed',
                          profile_mu=1000., profile_variance=np.nan,
                          model_volume=np.nan, error=np.nan, shape=None, profile=None,
                          bridge_sigma=sigma, bridge_steps=bridge_steps, depth=np.nan,
                          coarse_volatility=price_features(part.price)['volatility'],
                          **path_features(paths))
            if target > 0:
                mu, variance, value, error = _fit_gaussian(response, target, means, variances,
                                                          candidates, tolerance)
                record.update(model_volume=value, error=error)
                if np.isfinite(variance):
                    profile, shape = liquidity.profile_components(basis, mu, variance)
                    record.update(success=True, status='fitted', profile_mu=mu, profile_variance=variance,
                                  shape=shape,
                                  profile=profile, depth=profile_depth(profile, paths[0, -1] / paths[0, 0]))
            records.append(record)
            progress.update(1)
    progress.close()
    if not records:
        raise ValueError('No complete calibration windows in train.')
    result = turnover_history(pd.DataFrame(records))
    result.attrs['history_order'], result.attrs['history_cv'] = select_history(result, k)
    return result


def prepare_generation(calibration, pool, window=24, k=5, bridge_steps=60):
    if ('bridge_steps' not in calibration or not calibration.bridge_steps.eq(bridge_steps).all()
            or not set(TransitionModel.factors).issubset(calibration.columns)
            or 'history_order' not in calibration.attrs):
        raise ValueError('Rebuild the hourly library: matching requires the same intrahour clock, depth and turnover history.')
    if 'steps' not in calibration or not calibration.steps.eq(window).all():
        raise ValueError('Generation window must match the calibrated window duration.')
    model = TransitionModel(calibration.loc[calibration.asset.eq(pool.symbol0)], k)
    initial = initial_profile(model.calibration, pool, model.calibration.end.max())
    values = SimpleNamespace(**{key: pool[key] for key in ['decimals0', 'decimals1', 'fee_bps']})
    return model, initial, values


def simulate_prices(calibration, pool, prices, window=24, tvl=20_000_000., k=5, seed=42,
                    bridge_steps=60, bridge_rng=None, jump_events=None, _prepared=None, record_matches=True):
    model, initial, pool = prepare_generation(calibration, pool, window, k, bridge_steps) if _prepared is None else _prepared
    profile_rng = np.random.default_rng(seed + 1)
    bridge_rng = np.random.default_rng(seed + 2) if bridge_rng is None else bridge_rng
    shape = initial['shape']
    features = {name: initial[name] for name in model.factors}
    events = np.asarray(() if jump_events is None else jump_events, dtype=float).reshape(-1, 2)
    values, dates = prices.to_numpy(), prices.index
    arrays, matches = None, []
    for left in range(0, len(prices) - 1, window):
        right = min(left + window, len(prices) - 1)
        p = values[left:right + 1]
        donor = model.next(shape, features, profile_rng)
        local = events[(events[:, 0] >= left) & (events[:, 0] < right)].copy() if len(events) else events
        profile, bridge_sigma = donor['profile'], donor['bridge_sigma']
        if len(local):
            local[:, 0] -= left
            fine_prices, hours, ends = bridge_prices_with_jumps(p, bridge_sigma, bridge_steps, bridge_rng, local)
        else:
            fine_prices = bridge_prices(p, bridge_sigma, bridge_steps, bridge_rng)
        fine = liquidity.transferred_arrays(fine_prices, profile, tvl, pool)
        if not np.isfinite(fine['liquidity']).all() or (fine['liquidity'] <= 0).any():
            raise ValueError(f'Nonpositive or invalid L in interval starting {prices.index[left]}; '
                             'the trajectory is rejected without clipping or resampling.')
        if len(local):
            volume = np.bincount(hours, weights=fine['volume'], minlength=len(p))
            fees = np.bincount(hours, weights=fine['fees'], minlength=len(p))
            growth = fee_growth_steps(fine_prices, pool.fee_bps)
            growth0 = np.bincount(hours[1:], weights=growth[:, 0], minlength=len(p))
            growth1 = np.bincount(hours[1:], weights=growth[:, 1], minlength=len(p))
        else:
            stride = bridge_steps + 1
            ends = np.arange(len(p)) * stride
            # Preserve the original reduction order on paths without events.
            flows = np.array([fine['volume'], fine['fees']]).T[1:].reshape(len(p) - 1, stride, 2).sum(axis=1)
            volume = np.concatenate((fine['volume'][:1], flows[:, 0]))
            fees = np.concatenate((fine['fees'][:1], flows[:, 1]))
            growth = fee_growth_steps(fine_prices, pool.fee_bps).reshape(len(p) - 1, stride, 2).sum(axis=1)
            growth0 = np.concatenate(([0.], growth[:, 0]))
            growth1 = np.concatenate(([0.], growth[:, 1]))
        starts = ends[:-1] + 1
        opening = np.concatenate((p[:1], fine_prices[starts]))
        closing = np.concatenate((p[:1], fine_prices[ends[1:]]))
        high = np.concatenate((p[:1], np.maximum.reduceat(fine_prices, starts)))
        low = np.concatenate((p[:1], np.minimum.reduceat(fine_prices, starts)))
        frame = dict(price=fine['price'][ends], liquidity=fine['liquidity'][ends], volume=volume,
                     fees=fees, tvl=np.full(len(p), tvl), open=opening, high=high, low=low,
                     close=closing, fee_growth0=growth0, fee_growth1=growth1,
                     fee_growth=fine['price'][ends] * growth0 + growth1)
        shape = liquidity.transferred_shape(p, profile)
        previous_flow = [features['turnover']] + [features[f'turnover_lag_{i}']
                                                  for i in range(1, model.history_order)]
        features = dict(price_features(fine_prices),
                        coarse_volatility=np.diff(np.log(p)).std(),
                        depth=profile_depth(profile, p[-1] / p[0]),
                        turnover=24 * volume.sum() / (tvl * (len(p) - 1)))
        features.update({f'turnover_lag_{i}': previous_flow[i - 1]
                         for i in range(1, model.history_order + 1)})
        if arrays is None:
            arrays = {name: np.empty(len(prices), dtype=value.dtype) for name, value in frame.items()}
        skip = int(left > 0)
        for name, value in frame.items():
            arrays[name][left + skip:right + 1] = value[skip:]
        if record_matches:
            matches.append(dict(start=dates[left], end=dates[right], donor_pool=donor.get('source_pool', donor['pool']),
                                donor_start=donor['start'], profile_mu=donor['profile_mu'],
                                profile_variance=donor['profile_variance'], bridge_sigma=bridge_sigma))
    market = pd.DataFrame(arrays)
    market.index = prices.index.rename('timestamp')
    return market, pd.DataFrame(matches) if record_matches else None


def generate(calibration, pool, initial_price, sigma, drift, steps, window=24, tvl=20_000_000.,
             k=5, seed=42, start='2026-01-01', rng=None, bridge_steps=60,
             jump_params=None, jump_rng=None, _prepared=None, jump_scale=1., record_matches=True):
    if steps < 1:
        raise ValueError('steps must be positive')
    if not np.isfinite(jump_scale) or jump_scale <= 0:
        raise ValueError('jump_scale must be positive and finite')
    rng = np.random.default_rng(seed) if rng is None else rng
    periods = 365 * 24
    noise = rng.standard_normal(steps)
    increments = ((drift - sigma**2 / 2) / periods
                  + sigma / np.sqrt(periods) * noise)
    events = None
    if jump_params is not None:
        jump_params = dict(jump_params, jump_sigma=jump_params['jump_sigma'] * jump_scale)
        jump_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x4A554D50])) if jump_rng is None else jump_rng
        events = sample_jumps(steps, jump_params, jump_rng)
        jump_flow = np.bincount(np.floor(events[:, 0]).astype(int), weights=events[:, 1], minlength=steps)
        sd, rate, mean, jump_sd = (jump_params[name] for name in ['sigma', 'intensity', 'jump_mean', 'jump_sigma'])
        compensated = jump_params['drift'] - rate * np.expm1(mean + jump_sd**2 / 2)
        increments = (compensated - sd**2 / 2) / periods + sd / np.sqrt(periods) * noise + jump_flow
    values = np.r_[initial_price, initial_price * np.exp(increments.cumsum())]
    prices = pd.Series(values, index=pd.date_range(start, periods=steps + 1, freq='h', tz='UTC'))
    bridge_rng = np.random.default_rng(rng.integers(0, 2**63))
    market, matches = simulate_prices(calibration, pool, prices, window, tvl, k, seed, bridge_steps, bridge_rng, events, _prepared, record_matches)
    if jump_params is not None:
        market.attrs.update(jump_events=tuple(map(tuple, events.tolist())), jump_intensity=float(rate),
                            jump_scale=float(jump_scale), price_model='merton')
    return market, matches


