"""Offline chartbook: held-out weekly quality, tau-reset episodes and jump tails."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from . import generator as gen
from .pipeline import manifest, json_safe, _generation_key, _evaluation_key, _backtest_key, cache, load_pickle, stamp

STRATEGY = ['accumulated_return', 'sharpe', 'max_drawdown', 'cvar_975']
LABELS = {'daily_volume_tvl': 'Объём / TVL за сутки', 'daily_fee_growth': 'Fee growth за сутки',
          'median_liquidity_base': 'Активная L на $1 млн TVL', 'daily_volume_tvl_cv': 'CV суточного оборота',
          'accumulated_return': 'Доходность', 'sharpe': 'Sharpe', 'max_drawdown': 'Max drawdown', 'cvar_975': 'CVaR 97,5%'}
COLORS = ['#342f87', '#447e79', '#924e8a', '#bb895b']


def _distribution(rows, field, weights=None):
    values = rows[field].to_numpy(dtype=float)
    weights = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[valid], weights[valid]
    if not len(values):
        return None
    levels = np.r_[.025, .975, np.linspace(0, 1, min(401, len(values)))]
    if np.ptp(weights) == 0:
        quantiles, mean = np.quantile(values, levels), values.mean()
    else:
        order = np.argsort(values)
        positions = (np.cumsum(weights[order]) - weights[order] / 2) / weights.sum()
        quantiles, mean = np.interp(levels, positions, values[order]), np.average(values, weights=weights)
    return dict(n=len(values), mean=float(mean), values=quantiles[2:].tolist(),
                lo=float(quantiles[0]), hi=float(quantiles[1]))


def _cells(frame, fields):
    records = []
    names = ['series', 'asset', 'fee_bps', 'tvl', 'source_pool']
    if 'scope' in frame:
        names += ['scope', 'tau']
    for key, rows in frame.groupby(names, dropna=False, sort=False):
        item = dict(zip(names, key))
        units = rows.batch if item['series'] == 'historical' else rows.path
        weights = units.map(1 / units.value_counts()).to_numpy()
        item['metrics'] = {field: _distribution(rows, field, weights) for field in fields}
        records.append(item)
    return records


def _density_records(returns):
    records = []
    fields = ['asset', 'fee_bps', 'cohort', 'source_pool']
    for key, rows in returns.groupby(fields, dropna=False, sort=False):
        counts = rows.groupby('bin')['count'].sum()
        low, high = int(counts.index.min()), int(counts.index.max())
        # Smooth on the original 0.2-sigma grid, including empty bins and both tails.
        support = counts.loc[counts.gt(0)]
        centers = (support.index.to_numpy(dtype=float) + .5) * .2
        if len(centers) > 1:
            kde = gaussian_kde(centers, weights=support.to_numpy(dtype=float))
            width_kde = float(np.sqrt(kde.covariance[0, 0]))
            line_x = np.linspace(centers.min() - 3 * width_kde, centers.max() + 3 * width_kde, 1600)
            smooth = kde(line_x)
        else:
            line_x = np.linspace(centers[0] - .6, centers[0] + .6, 301)
            smooth = np.exp(-.5 * ((line_x - centers[0]) / .2)**2) / (.2 * np.sqrt(2 * np.pi))
        if high - low + 1 > 1600:
            edges = np.linspace(low, high + 1, 801)
            hist, _ = np.histogram(counts.index, bins=edges, weights=counts.to_numpy())
            width = (edges[1] - edges[0]) * .2
            x = ((edges[:-1] + edges[1:]) / 2 + .5) * .2
            bars = hist / hist.sum() / width
        else:
            dense = counts.reindex(np.arange(low, high + 1), fill_value=0).to_numpy(dtype=float)
            x, bars, width = (np.arange(low, high + 1) + .5) * .2, dense / dense.sum() / .2, .2
        records.append(dict(zip(fields, key), x=x.tolist(), bars=bars.tolist(), width=float(width),
                            line_x=line_x.tolist(), line_y=smooth.tolist(),
                            tail=float(counts.loc[np.abs((counts.index + .5) * .2) >= 3].sum() / counts.sum())))
    return records


def payload(validation, strategies, returns, scenarios, pools, config, audit=None, calibration=None):
    quality = validation.loc[validation.split.eq('validation') & ~validation.is_stress].copy()
    quality.loc[quality.series.eq('historical'), 'tvl'] = 0.
    train = validation.loc[validation.split.eq('train') & validation.series.eq('historical')].copy()
    train['tvl'] = 0.
    curves = strategies.attrs.get('curves', [])
    strategies = strategies.copy(deep=False)
    strategies.attrs = {}
    source = pools.reset_index().to_dict('records')
    if audit is not None:
        source = pools.join(audit, how='left', rsuffix='_audit').reset_index().to_dict('records')
    if calibration:
        fits = {row['source_pool']: row for row in calibration.get('by_source', [])}
        for row in source:
            row.update(fits.get(row['code'], {}))
    return json_safe(dict(settings=config, sources=source, quality=_cells(quality, gen.QUALITY),
                          quality_train=_cells(train, gen.QUALITY),
                          strategies=[] if strategies.empty else _cells(strategies, STRATEGY),
                          curves=curves, returns=_density_records(returns),
                          labels=LABELS, colors=COLORS, calibration=calibration or {},
                          counts=dict(paths=len(scenarios), ordinary=int((~scenarios.is_stress).sum()),
                                      jump=int(scenarios.is_stress.sum()),
                                      real_batches=int(quality.series.eq('historical').sum()))))


def render(content, destination):
    from plotly.offline import get_plotlyjs
    template = Path(__file__).with_name('chartbook.html').read_text()
    encoded = json.dumps(content, ensure_ascii=False, allow_nan=False).replace('</', '<\\/')
    html = template.replace('__PLOTLY_JS__', get_plotlyjs()).replace('__CHARTBOOK_DATA__', encoded)
    destination = Path(destination)
    destination.write_text(html)
    return destination


def _curve_examples(output, run, curves, limit=20):
    """Recover examples from completed shards; means still use every backtest."""
    names = ['scope', 'series', 'asset', 'fee_bps', 'tvl', 'source_pool', 'tau']
    records = [dict(row) for row in curves]
    targets = {tuple(row[name] for name in names): row for row in records if row['series'] == 'synthetic'}
    examples = {key: [] for key in targets}
    key = _backtest_key(run)
    for number, item in sorted(run.get('backtest_shards', {}).items(), key=lambda pair: int(pair[0])):
        file = cache(output) / 'backtests' / f'{int(number):05d}.pkl'
        if item.get('key') != key or not file.is_file() or item.get('summary') != stamp(file):
            continue
        summary = load_pickle(file)
        for group, values in summary['curves'].groups.items():
            if group in examples:
                needed = limit - len(examples[group])
                if needed > 0:
                    examples[group].extend(values['samples'][:needed])
        if all(len(values) >= limit for values in examples.values()):
            break
    for key, row in targets.items():
        if len(examples[key]) > len(row['samples']):
            row['samples'] = examples[key]
    return records


def build_report(output, destination=None):
    output = Path(output); run = manifest(output)
    required = ['validation.parquet', 'strategy_metrics.parquet', 'returns.parquet', 'scenarios.parquet']
    missing = [name for name in required if not (output / name).is_file()]
    if missing:
        raise ValueError(f'Complete generation, validation and backtests before building the chartbook: {missing}')
    if run.get('artifacts', {}).get('generate', {}).get('key') != _generation_key(run):
        raise ValueError('Settings or numerical code changed. Complete the updated generation before rebuilding the report.')
    validation = pd.read_parquet(output / 'validation.parquet')
    strategies = pd.read_parquet(output / 'strategy_metrics.parquet')
    key = run['artifacts']['generate']['key']
    if validation.attrs.get('generation_key') != key or strategies.attrs.get('generation_key') != key:
        raise ValueError('Validation and backtests must belong to the same completed generation.')
    if (validation.attrs.get('historical_tvl_key') != _evaluation_key(run)
            or strategies.attrs.get('historical_tvl_key') != _evaluation_key(run)):
        raise ValueError('Run pipeline.validate(output) to update historical references at fixed registry TVL.')
    strategies.attrs['curves'] = _curve_examples(output, run, strategies.attrs.get('curves', []))
    content = payload(validation, strategies, pd.read_parquet(output / 'returns.parquet'),
                      pd.read_parquet(output / 'scenarios.parquet'),
                      pd.DataFrame(run['pools']).set_index('code'), run['settings'],
                      pd.DataFrame(run['audit']).set_index('code'), run.get('calibration'))
    return render(content, destination or output / 'chartbook.html')


def preview(validation, strategies, returns, scenarios, dataset, config):
    """The identical report in notebook memory; no files are written."""
    from IPython.display import HTML
    from plotly.offline import get_plotlyjs
    content = payload(validation, strategies, returns, scenarios, dataset['pools'], config, dataset['audit'])
    text = json.dumps(content, ensure_ascii=False, allow_nan=False).replace('</', '<\\/')
    html = Path(__file__).with_name('chartbook.html').read_text()
    return HTML(html.replace('__PLOTLY_JS__', get_plotlyjs()).replace('__CHARTBOOK_DATA__', text))
