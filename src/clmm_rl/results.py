"""Read cached results, build compact tables and plot any experiment selection."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from clmm_rl.fractal_adapter import reset_actions
from clmm_rl.lp_env import LPEnv
from clmm_rl.markets import HistoricalMarkets, context, stamp
from . import chartbook


def _folders(value):
    values = [value] if isinstance(value, (str, Path)) else list(value)
    result = []
    for value in map(Path, values):
        if (value / 'run.json').is_file():
            result.append(value.resolve())
        elif value.is_dir():
            result.extend(p.parent.resolve() for p in sorted(value.rglob('run.json')))
        else:
            raise FileNotFoundError(value)
    return list(dict.fromkeys(result))


class Results:
    def __init__(self, outputs, *, references=None, algorithms=None):
        self.outputs = _folders(outputs)
        self.references = {label: _folders(folders) for label, folders in (references or {}).items()}
        self.runs = {}
        for folder in [*self.outputs, *[f for fs in self.references.values() for f in fs]]:
            run = json.loads((folder / 'run.json').read_text())
            if not run.get('complete'):
                raise ValueError(f'{folder}: incomplete experiment.')
            run['active_models'] = [name for name in run.get('active_models', run['models']) if '_fixed_' in name or name.endswith('_adaptive')]
            if algorithms is not None:
                run['active_models'] = [name for name in run['active_models']
                                        if name.split('_', 1)[0] in algorithms]
            run['benchmarks'] = {name: saved for name, saved in run.get('benchmarks', {}).items()
                                 if name.startswith('tau_') or name in ('hodl', 'buy_and_hold')}
            for label in run.get('active_models', run['models']):
                saved = run['models'][label]
                for name, expected in {**saved.get('files', {}), **saved.get('evaluation_files', {})}.items():
                    file = folder / name
                    if not file.is_file() or stamp(file) != expected:
                        raise ValueError(f'{file}: saved cache is missing or changed; no training was started.')
            for saved in run.get('benchmarks', {}).values():
                for name, expected in saved['files'].items():
                    file = folder / name
                    if not file.is_file() or stamp(file) != expected:
                        raise ValueError(f'{file}: saved benchmark is missing or changed.')
            self.runs[folder] = run
        configs = [run['config'] for run in self.runs.values()]
        self.multiple_modes = len({cfg.get('decision_mode', 'scheduled_or_exit') for cfg in configs}) > 1
        self.multiple_rewards = len({cfg.get('reward_type', 'capital') for cfg in configs}) > 1

    def series_id(self, name, cfg, reference=''):
        mode = cfg.get('decision_mode', 'scheduled_or_exit')
        if name in ('hodl', 'buy_and_hold') or name.startswith('tau_'):
            return name
        tags = [reference or cfg.get('reward_type', 'capital')] if reference or self.multiple_rewards else []
        if self.multiple_modes:
            tags.append(mode)
        return name + ('@' + ' · '.join(tags) if tags else '')

    @staticmethod
    def reference_folders(references, selected=None):
        result = {}
        for label, root in (references or {}).items():
            folders = []
            candidates = _folders(root)
            if not candidates:
                raise ValueError(f'{label}: no completed reference experiments.')
            for folder in candidates:
                cfg = json.loads((folder / 'run.json').read_text())['config']
                if selected is None or (cfg['asset'], cfg['fee_tier']) in selected:
                    folders.append(folder)
            if folders:
                result[label] = folders
        return result

    def _read(self, suffix, include_references=True, benchmarks=True):
        frames, seen_benchmarks = [], set()
        sources = [('', self.outputs)]
        if include_references:
            sources += list(self.references.items())
        for reference, folders in sources:
            for folder in folders:
                run = self.runs[folder]
                cfg = run['config']
                group = f"{cfg['asset']} · {cfg['fee_tier'] / 10000:g}%"
                names = list(run.get('active_models', run['models']))
                if benchmarks and suffix != 'training':
                    for name in run.get('benchmarks', {}):
                        key = (group, self.series_id(name, cfg))
                        if key not in seen_benchmarks:
                            names.append(name)
                            seen_benchmarks.add(key)
                for name in names:
                    file = folder / f'{name}_{suffix}.parquet'
                    if not file.exists() and suffix == 'training':
                        continue
                    table = pd.read_parquet(file)
                    display = self.series_id(name, cfg, reference)
                    if 'timestamp' in table and not pd.to_datetime(table.timestamp, utc=True).lt('2026-01-01').all():
                        raise ValueError('The regular report accepts only history before 2026.')
                    frames.append(table.assign(strategy=display, group=group,
                                               reward_type=cfg.get('reward_type', 'capital')))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def metrics(self, include_references=False, benchmarks=False):
        return self._read('metrics', include_references, benchmarks)

    @staticmethod
    def _select_models(table, models):
        if models is None:
            return table
        base = table.strategy.str.partition('@')[0]
        return table.loc[base.isin(models) | ~base.str.startswith(('DQN_', 'PPO_'))]

    def summary(self, include_references=False, benchmarks=False, models=None):
        table = self._select_models(self.metrics(include_references, benchmarks), models)
        columns = ['group', 'source_pool', 'strategy', 'accumulated_return', 'sharpe',
                   'max_drawdown', 'cvar_975', 'accumulated_fees', 'resets']
        table = table[columns].sort_values(['group', 'source_pool', 'strategy']).copy()
        table['strategy'] = table.strategy.map(chartbook.label)
        return table

    def training_summary(self):
        rows = []
        for folder in self.outputs:
            run = self.runs[folder]
            cfg = run['config']
            for name in run.get('active_models', run['models']):
                saved = run['models'][name]
                rows.append(dict(group=f"{cfg['asset']} · {cfg['fee_tier'] / 10000:g}%", model=chartbook.label(self.series_id(name, cfg)),
                    paths=saved.get('visited_paths'), episodes=saved.get('completed_episodes'),
                    minutes=saved.get('seconds', 0.) / 60))
        return pd.DataFrame(rows)

    def plot_rewards(self, window=100, include_references=False, models=None):
        table = self._read('training', include_references, False)
        return chartbook.plot_rewards(self._select_models(table, models), window)

    def plot_equity(self, include_references=True, models=None, benchmarks=None):
        table = self._select_models(self._read('equity', include_references), models)
        if benchmarks is not None:
            table = table[table.strategy.str.startswith(('DQN_', 'PPO_')) | table.strategy.isin(benchmarks)]
        return chartbook.plot_equity(table)

    def plot_actions(self, include_references=True, models=None, benchmarks=True):
        return chartbook.plot_actions(self._select_models(self._read('equity', include_references, benchmarks), models))

    def policy_comparison(self, generator):
        return summarize(comparison_rows(self, generator))

    def build_report(self, destination=None, reward_window=100, comparison=None):
        return chartbook.build_report(self, destination, reward_window=reward_window, comparison=comparison)


def load(outputs, *, references=None, algorithms=None):
    """Read finished runs only. Never trains or recalculates a backtest."""
    result = Results(outputs, references=references, algorithms=algorithms)
    if not result.runs:
        raise ValueError('No saved experiments in the selected folders.')
    return result


def outside_fraction(curve, frame, spacing):
    # At t measure against the position held from t-1; a RESET at t acts afterwards.
    curve = curve.sort_values('timestamp')
    if not pd.DatetimeIndex(curve.timestamp).equals(pd.DatetimeIndex(frame.timestamp)):
        raise ValueError('Historical timestamps do not match cached actions.')
    price = frame.price.to_numpy()
    opened = np.flatnonzero(curve.action.to_numpy() > 0)
    if not len(opened) or opened[0] != 0:
        raise ValueError('Expected an opening transaction at the first observation.')
    width = curve.tau.to_numpy()[opened]
    lower, upper = np.empty(len(width)), np.empty(len(width))
    for tau in np.unique(width):
        bounds = reset_actions(1., int(tau), spacing, close=False)[0].action.args
        selected = width == tau
        lower[selected] = price[opened[selected]] * bounds['price_lower']
        upper[selected] = price[opened[selected]] * bounds['price_upper']
    position = np.searchsorted(opened, np.arange(1, len(price)), side='left') - 1
    return float(np.mean((price[1:] < lower[position]) | (price[1:] > upper[position])))


def comparison_rows(results, generator):
    benchmarks = {}
    for folder, run in results.runs.items():
        for label in run.get('benchmarks', {}):
            if label.startswith('tau_'):
                for row in pd.read_parquet(folder / f'{label}_metrics.parquet').itertuples():
                    benchmarks[row.source_pool, int(label[4:])] = (row.accumulated_return, row.sharpe)
    rows, history = [], {}
    for folder in results.outputs:
        run = results.runs[folder]
        cfg = run['config']
        group = (cfg['asset'], cfg['fee_tier'])
        if group not in history:
            ctx = context(generator, *group)
            markets = HistoricalMarkets(ctx)
            env = LPEnv(markets, ctx['pool'])
            history[group] = dict(zip(markets.sources, markets.frames)), env.spacing
            env.close()
        frames, spacing = history[group]
        for label in run['active_models']:
            params = run['models'][label]['training_inputs']
            fixed = params['fixed_tau']
            family = 'adaptive' if fixed is None else 'fixed'
            widths = params['taus'] if fixed is None else [fixed]
            equity = pd.read_parquet(folder / f'{label}_equity.parquet')
            metrics = pd.read_parquet(folder / f'{label}_metrics.parquet').set_index('source_pool')
            for pool, curve in equity.groupby('source_pool'):
                stats = metrics.loc[pool]
                thresholds = np.max([benchmarks[pool, w] for w in widths], axis=0)
                rows.append(dict(family=family, algorithm=params['algorithm'], reward=cfg['reward_type'],
                                 mode=cfg['decision_mode'], pool=pool,
                                 return_win=int(stats.accumulated_return > thresholds[0] + 1e-10),
                                 sharpe_win=int(stats.sharpe > thresholds[1] + 1e-10),
                                 zero_resets=int(stats.resets == 0),
                                 outside=outside_fraction(curve, frames[pool], spacing)))
    return pd.DataFrame(rows)


def summarize(rows):
    return (rows.groupby(['family', 'algorithm', 'reward', 'mode'], as_index=False)
            .agg(count=('pool', 'size'), return_wins=('return_win', 'sum'),
                 sharpe_wins=('sharpe_win', 'sum'), zero_resets=('zero_resets', 'sum'),
                 outside=('outside', 'mean')))
