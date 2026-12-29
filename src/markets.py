"""Read synthetic markets and real history strictly before the research cutoff."""

from collections import OrderedDict
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FIELDS = ['price', 'liquidity', 'volume', 'fees']

HISTORY_END = pd.Timestamp('2026-01-01', tz='UTC')


def stamp(path):
    info = Path(path).stat()
    return [info.st_size, info.st_mtime_ns]


def context(generator, asset='ETH', fee_tier=100):
    folder = Path(generator) / 'output'
    run = json.loads((folder / 'manifest.json').read_text())
    if run.get('schema') != 4:
        raise ValueError('Expected the current shared-library CLMM-Gen output (schema 4).')
    asset, fee_tier = str(asset).upper(), int(fee_tier)
    entries = [e for e in run['pools'] if e['asset'] == asset and e['fee_bps'] == fee_tier]
    if not entries:
        available = sorted({(e['asset'], e['fee_bps']) for e in run['pools']})
        raise ValueError(f'Unknown asset/fee class; available: {available}.')
    codes = [e['code'] for e in entries]
    dimensions = {(e['decimals0'], e['decimals1']) for e in entries}
    if len(dimensions) != 1:
        raise ValueError('This asset/fee class contains incompatible token units.')
    d0, d1 = dimensions.pop()
    pool = pd.Series(dict(asset=asset, symbol0=asset, symbol1='USD', decimals0=d0,
                          decimals1=d1, fee_bps=fee_tier))
    artifacts = run.get('artifacts', {})
    for stage in ['prepare', 'generate']:
        saved = artifacts.get(stage, {})
        names = (["history.parquet"] if stage == 'prepare' else
                 [n for n in saved.get('files', {}) if n.startswith('trajectories/') or n == 'scenarios.parquet'])
        if not saved.get('files') or not names:
            raise ValueError(f'Complete pipeline.{stage} before loading RL data.')
        for name in names:
            file = folder / name
            if not file.exists() or [file.stat().st_size, file.stat().st_mtime_ns] != saved['files'].get(name):
                raise ValueError(f'{name} is missing or changed; complete pipeline.{stage}.')
    if any(row['key'] != artifacts['generate']['key'] for row in run.get('generation_shards', {}).values()):
        raise ValueError('The generated shards belong to different runs.')
    fit_end = pd.to_datetime(run['calibration']['fit_end'], utc=True)
    if pd.isna(fit_end) or fit_end >= HISTORY_END:
        raise ValueError('Synthetic data must be calibrated strictly before 2026.')
    period = [('timestamp', '<', HISTORY_END.to_pydatetime())]
    history = pd.read_parquet(folder / 'history.parquet', filters=[('source_pool', 'in', codes), *period])
    history['timestamp'] = pd.to_datetime(history.timestamp, utc=True)
    history['interval_start'] = pd.to_datetime(history.interval_start, utc=True)
    selected = (history.timestamp.lt(HISTORY_END) & history.interval_start.lt(HISTORY_END)
                & history.split.ne('holdout'))
    history = history.loc[selected].sort_values(['source_pool', 'timestamp'])
    if history.empty:
        raise ValueError('No real observations for this asset/fee class in the requested period.')
    plan = pd.read_parquet(folder / 'scenarios.parquet')
    plan = plan.loc[plan.asset.eq(asset) & plan.fee_bps.eq(fee_tier)].copy()
    if plan.empty or plan.path.duplicated().any():
        raise ValueError('No unique synthetic paths for the selected asset and fee tier.')
    return dict(entries=entries, settings=run['settings'], folder=folder,
                pool=pool, history=history,
                history_before=str(HISTORY_END),
                calibration_end=str(fit_end), plan=plan,
                source={stage: artifacts[stage] for stage in ['prepare', 'generate']})


class Shards:
    """Open a few parquet files; one row group per synthetic path."""
    def __init__(self, folder, kind, shard_paths, cache_size=4):
        self.folder, self.kind, self.shard_paths = Path(folder), kind, shard_paths
        self.cache_size, self.files = cache_size, OrderedDict()

    def read(self, path, columns):
        number, offset = divmod(int(path), self.shard_paths)
        if number not in self.files:
            self.files[number] = pq.ParquetFile(self.folder / self.kind / f'{number:05d}.parquet')
            if len(self.files) > self.cache_size:
                _, old = self.files.popitem(last=False)
                old.close()
        self.files.move_to_end(number)
        file = self.files[number]
        group = offset
        metadata = file.metadata.row_group(group)
        expected = {'path': int(path)}
        for name, value in expected.items():
            stats = metadata.column(file.schema_arrow.get_field_index(name)).statistics
            if stats is None or stats.min != value or stats.max != value:
                raise ValueError(f'{self.kind}: row group does not match {expected}.')
        return file.read_row_group(group, columns=columns, use_threads=False).to_pandas()

    def close(self):
        for file in self.files.values():
            file.close()
        self.files.clear()


class SavedMarkets:
    def __init__(self, ctx, paths=None, episode_steps=0, seed=42, cache_size=128):
        registry = ctx['plan'].sort_values('path')
        count = len(registry) if paths is None else int(paths)
        if not 1 <= count <= len(registry):
            raise ValueError(f'paths must be between 1 and {len(registry)} for this asset/fee class.')
        selection = np.random.default_rng(seed).permutation(len(registry))[:count]
        self.registry = registry.iloc[np.sort(selection)].reset_index(drop=True)
        self.pool = ctx['pool']
        self.steps = int(episode_steps or ctx['settings']['dataset_steps'])
        if not 1 <= self.steps <= ctx['settings']['dataset_steps']:
            raise ValueError('episode_steps exceeds the saved trajectory horizon.')
        self.tvls = self.registry.tvl.to_numpy(dtype=float)
        self.path_ids = self.registry.path.to_numpy(dtype=int)
        self.lengths = np.full(count, self.steps, dtype=int)
        self.order = np.random.default_rng(seed).permutation(count)
        self.cache, self.cache_size = OrderedDict(), cache_size
        self.shards = Shards(ctx['folder'], 'trajectories', ctx['settings']['shard_paths'])

    def __len__(self):
        return len(self.registry)

    def _load(self, index):
        if index not in self.cache:
            frame = self.shards.read(self.path_ids[index], ['timestamp', *FIELDS]).iloc[:self.steps + 1]
            if len(frame) != self.steps + 1:
                raise ValueError('Saved trajectory is shorter than the requested horizon.')
            self.cache[index] = (frame[FIELDS].to_numpy(), pd.DatetimeIndex(frame.timestamp))
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]

    def get(self, index):
        return self._load(index)[0]

    def dates(self, index):
        return self._load(index)[1]

    def close(self):
        self.cache.clear()
        self.shards.close()


class HistoricalMarkets:
    """One complete historical path per pool, retaining gaps in its timestamps."""
    def __init__(self, ctx):
        history = ctx['history']
        if history.duplicated(['source_pool', 'timestamp']).any():
            raise ValueError('Duplicate historical hours.')
        frames = []
        for _, part in history.groupby('source_pool', sort=False):
            part = part.sort_values('timestamp')
            if not part.timestamp.lt(HISTORY_END).all() or not part.interval_start.lt(HISTORY_END).all():
                raise ValueError('2026 observations are excluded from this experiment.')
            # Missing hours do not reset capital or the position, and earn no invented fees.
            first = part.iloc[:1].copy()
            first['timestamp'] = first.interval_start
            first['price'] = first.open
            first[['volume', 'fees']] = 0.
            frames.append(pd.concat([first, part], ignore_index=True))
        if not frames:
            raise ValueError('No historical episodes before 2026.')
        self.pool, self.frames = ctx['pool'], frames
        self.path_ids = np.arange(len(frames))
        self.lengths = np.array([len(f) - 1 for f in frames])
        self.sources = np.array([f.source_pool.iloc[0] for f in frames])
        tvls = {entry['code']: entry['tvl_usd'] for entry in ctx['entries']}
        self.tvls = np.array([tvls[code] for code in self.sources], dtype=float)
        self.steps = int(self.lengths.min())

    def __len__(self):
        return len(self.frames)

    def get(self, index):
        return self.frames[index][FIELDS].to_numpy()

    def dates(self, index):
        return pd.DatetimeIndex(self.frames[index].timestamp)

    def close(self):
        self.frames.clear()
