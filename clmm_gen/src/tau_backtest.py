"""Compiled original Fractal hourly tau-reset accounting and matched continuous episodes."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ._compiled import kernel
from .generation_pool import TaskPool
from .market_data import batch_frames, observed_parts


def cvar_975(balance):
    """Empirical ES: average loss in the worst 2.5% of hourly NAV returns."""
    nav = np.asarray(balance, dtype=float)
    if len(nav) < 2 or not np.isfinite(nav).all() or (nav <= 0).any():
        return np.nan
    losses = np.sort(1 - nav[1:] / nav[:-1])[::-1]
    mass = len(losses) * .025
    weights = np.clip(mass - np.arange(len(losses)), 0., 1.)
    return float(losses @ weights / mass)


def _curve_metrics(nav, seconds):
    years = seconds / (60 * 60 * 24 * 365)
    returns = nav[1:] / nav[:-1] - 1
    sd = returns.std(ddof=1) if len(returns) > 1 else 0.
    accumulated = nav[-1] / nav[0] - 1
    return dict(accumulated_return=float(accumulated) if years > 0 else 0.,
                apy=float(accumulated / years) if years > 0 else 0.,
                sharpe=float(returns.mean() / sd * np.sqrt(len(nav) / years))
                if years > 0 and sd > 0 and np.isfinite(sd) else 0.,
                max_drawdown=float(np.min(nav / np.maximum.accumulate(nav) - 1)),
                terminal_capital=float(nav[-1]), cvar_975=cvar_975(nav))


def _solve(price, depth, fees, dates, pool, taus, balance, spacing, comparison_steps):
    if (not len(price) or balance <= 0 or spacing <= 0 or not taus or min(taus) <= 0
            or not np.isfinite(price).all() or (price <= 0).any()
            or not np.isfinite(depth).all() or (depth < 0).any()
            or not np.isfinite(fees).all() or (fees < 0).any()):
        raise ValueError('Backtests require positive prices, balance and widths, and nonnegative finite L and fees.')
    equity = kernel().tau_curves(price, depth, fees, taus, balance, float(pool.fee_bps) / 1e6,
                                 spacing, int(pool.decimals0), int(pool.decimals1))
    count = len(price) if comparison_steps is None else min(len(price), comparison_steps + 1)
    seconds = (dates[-1] - dates[0]).total_seconds()
    comparison_seconds = (dates[count - 1] - dates[0]).total_seconds()
    records = []
    for nav in equity:
        metrics = _curve_metrics(nav, seconds)
        comparison = metrics if count == len(nav) else _curve_metrics(nav[:count], comparison_seconds)
        records.append(dict(**metrics, **{'comparison_' + key: value for key, value in comparison.items()}))
    return equity, records


def _arrays(market):
    return tuple(np.ascontiguousarray(market[name].to_numpy(dtype=float))
                 for name in ['price', 'liquidity', 'fees'])


def pool_values(asset, fee):
    return SimpleNamespace(decimals0=18 if asset == 'ETH' else 8, decimals1=6, fee_bps=int(fee))


def spacing(fee):
    return {100: 1, 500: 10, 3000: 60, 10000: 200}[int(fee)]


def solve_path(market, record, config):
    pool = pool_values(record['asset'], record['fee_bps'])
    annual, full = _solve(*_arrays(market), market.index, pool, config['taus'], config['initial_balance'],
                           spacing(pool.fee_bps), None)
    common = {key: record[key] for key in ['asset', 'fee_bps', 'tvl', 'is_stress']}
    common.update(path=int(record['path']), source_pool='', calendar_batch=-1, series='synthetic')
    rows = []
    for tau, values in zip(config['taus'], full):
        rows.append(dict(**common, scope='annual', tau=tau, steps=len(market) - 1,
                         **{key: value for key, value in values.items() if not key.startswith('comparison_')}))
    weekly = []
    for episode, part in enumerate(observed_parts(market, record)):
        equity, metrics = _solve(*_arrays(part), part.index, pool, config['taus'], config['initial_balance'],
                                 spacing(pool.fee_bps), None)
        weekly.append(equity)
        for tau, values in zip(config['taus'], metrics):
            rows.append(dict(**common, scope='weekly', tau=tau, batch=f'synthetic:{record["path"]}',
                             episode=episode, steps=len(part) - 1,
                             **{key: value for key, value in values.items() if not key.startswith('comparison_')}))
    return annual, weekly, rows


def solve_history(dataset, config):
    rows, curves = [], []
    for batch, code, calendar, parts in batch_frames(dataset['history'], dataset['batches'], 'validation', config['window']):
        pool = dataset['pools'].loc[code]
        base_tvl = float(parts[0].tvl.iloc[0])
        for tvl in config['tvl_grid']:
            scale = tvl / base_tvl
            for episode, market in enumerate(parts):
                price, depth, fees = _arrays(market)
                equity, metrics = _solve(price, depth * scale, fees * scale, market.index, pool, config['taus'],
                                         config['initial_balance'], spacing(pool.fee_bps), None)
                for tau, nav, values in zip(config['taus'], equity, metrics):
                    rows.append(dict(path=-1, batch=batch, source_pool=code, asset=pool.asset,
                                     fee_bps=int(pool.fee_bps), tvl=float(tvl), reference_tvl=base_tvl, is_stress=False,
                                     calendar_batch=calendar, series='historical', scope='weekly', tau=tau,
                                     episode=episode, steps=len(market) - 1,
                                     **{key: value for key, value in values.items() if not key.startswith('comparison_')}))
                    curves.append((pool.asset, int(pool.fee_bps), float(tvl), code, tau,
                                   nav / config['initial_balance'], 1 / len(parts)))
    return pd.DataFrame(rows), curves


_context = None


def initialize(plan, config):
    global _context
    kernel()
    _context = plan, config, None, None


def execute(job):
    global _context
    path, group = job
    plan, config, previous, file = _context
    if str(path) != previous:
        if file is not None:
            file.close()
        file = pq.ParquetFile(path)
        _context = plan, config, str(path), file
    market = file.read_row_group(group, columns=['timestamp', 'price', 'liquidity', 'fees', 'path'],
                                 use_threads=False).to_pandas()
    number = int(market.path.iloc[0])
    market = market.drop(columns='path').set_index('timestamp')
    record = plan.loc[number].to_dict()
    record['path'] = number
    annual, weekly, rows = solve_path(market, record, config)
    points = np.round(np.linspace(0, len(market) - 1, min(361, len(market)))).astype(int)
    return number, market.index, annual, weekly, rows, annual[:, points] / config['initial_balance']


def backtest_pool(plan, config):
    kernel()
    return TaskPool(initialize, (plan, config), config.get('backtest_workers', config['workers']))


def ordered_backtests(path, plan, config, runner=None):
    if runner is None:
        with backtest_pool(plan, config) as pool:
            yield from ordered_backtests(path, plan, config, pool)
        return
    file = pq.ParquetFile(path)
    count = file.num_row_groups
    file.close()
    yield from runner.map(execute, ((str(path), group) for group in range(count)))


class CurveSummary:
    """Streaming means and a small fixed set of examples; no full path matrix in RAM."""
    def __init__(self):
        self.groups = {}

    def add(self, scope, series, asset, fee, tvl, source, tau, nav, weight=1.):
        key = (scope, series, asset, int(fee), float(tvl), source, int(tau))
        nav = np.asarray(nav, dtype=float)
        if scope == 'weekly':
            nav = np.interp(np.linspace(0, 1, 101), np.linspace(0, 1, len(nav)), nav)
        if key not in self.groups:
            self.groups[key] = dict(total=np.zeros(len(nav)), count=0, samples=[])
        group = self.groups[key]
        group['total'] += nav * weight
        group['count'] += weight
        if len(group['samples']) < 4:
            group['samples'].append(nav.tolist())

    def merge(self, other):
        for key, value in other.groups.items():
            if key not in self.groups:
                self.groups[key] = value
            else:
                group = self.groups[key]
                group['total'] += value['total']
                group['count'] += value['count']
                group['samples'] = (group['samples'] + value['samples'])[:4]

    def records(self):
        names = ['scope', 'series', 'asset', 'fee_bps', 'tvl', 'source_pool', 'tau']
        return [dict(zip(names, key), count=value['count'],
                     mean=(value['total'] / value['count']).tolist(), samples=value['samples'])
                for key, value in self.groups.items()]


def backtest_memory(dataset, bank, plan, scenarios, config):
    from tqdm.auto import tqdm
    kernel()
    historical, history_curves = solve_history(dataset, config)
    curves = CurveSummary()
    for asset, fee, tvl, source, tau, nav, weight in history_curves:
        curves.add('weekly', 'historical', asset, fee, tvl, source, tau, nav, weight)
    records = [historical]
    for (path, record), market in tqdm(zip(plan.iterrows(), scenarios), total=len(plan), desc='Backtests'):
        record = record.to_dict(); record['path'] = int(path)
        annual, weekly, rows = solve_path(market, record, config)
        records.append(pd.DataFrame(rows))
        points = np.round(np.linspace(0, len(market) - 1, min(361, len(market)))).astype(int)
        for i, tau in enumerate(config['taus']):
            curves.add('annual', 'synthetic', record['asset'], record['fee_bps'], record['tvl'], '', tau,
                       annual[i, points] / config['initial_balance'])
            for episode in weekly:
                curves.add('weekly', 'synthetic', record['asset'], record['fee_bps'], record['tvl'], '', tau,
                           episode[i] / config['initial_balance'], 1 / len(weekly))
    result = pd.concat(records, ignore_index=True)
    result.attrs['curves'] = curves.records()
    return result
