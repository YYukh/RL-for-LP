"""Causal indicators on observed rows, shared by synthetic and real markets."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from collections import OrderedDict
import json
import multiprocessing

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.signal import lfilter
from tqdm import tqdm

from clmm_rl.markets import HistoricalMarkets, stamp, FIELDS, Shards

DEFAULTS = dict(window=24, short_window=4, long_window=168, rsi_window=14)
# Change this for new formulas or missing-value rules, not for faster execution.
FORMULA_VERSION = 1
LEGACY_DEFAULT_ID = '1311119503301e1fa15b5163c69a5be2e7f36aed05052e5c0015623747ea85e0'
GROUPS = ('price', 'volatility', 'pool', 'time', 'policy')
# Near-zero positive L can produce valid ratios above float32's range.
# Keep these in float64 until the train-fitted scaling has been applied.
WIDE_COLUMNS = frozenset(('pool:liquidity_change', 'pool:volume_per_liquidity',
                          'pool:fees_per_liquidity', 'economic:volume_per_variance',
                          'economic:liquidity_adjusted_fees', 'economic:fees_per_variance'))
# Keep the raw cache intact; these unbounded ratios are not model inputs.
EXCLUDED_MARKET = WIDE_COLUMNS
POLICY_NAMES = ('position_tau_log', 'distance_lower', 'distance_upper', 'relative_price',
                'in_range', 'steps_since_reset', 'steps_outside', 'in_range_share',
                'return_since_reset', 'position_il', 'position_net_return', 'reset_frequency')


def rolling(x, n, operation='sum'):
    """Full trailing windows; missing observations stay missing, never forward-filled."""
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x)
    counts = np.r_[0, np.cumsum(valid)]
    result = np.full(len(x), np.nan)
    if len(x) < n:
        return result
    good = counts[n:] - counts[:-n] == n
    if operation in ('min', 'max'):
        function = minimum_filter1d if operation == 'min' else maximum_filter1d
        values = function(np.where(valid, x, 0.), size=n, origin=(n - 1) // 2, mode='nearest')[n - 1:]
    else:
        # A global prefix sum loses a small window after an earlier large value.
        values = np.convolve(np.where(valid, x, 0.), np.ones(n), mode='valid')
        if operation == 'mean':
            values = values / n
    result[n - 1:] = np.where(good, values, np.nan)
    return result


def divide(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=np.isfinite(b) & (b != 0))


def std(x, n):
    result = np.full(len(x), np.nan)
    if len(x) >= n:
        # Centre within each window, since L can span many orders of magnitude.
        windows = np.lib.stride_tricks.sliding_window_view(x, n)
        result[n - 1:] = (windows - windows[:, :1]).std(axis=-1)
    return result


def correlation(x, y, n):
    result = np.full(len(x), np.nan)
    if len(x) >= n:
        a = np.lib.stride_tricks.sliding_window_view(x, n)
        b = np.lib.stride_tricks.sliding_window_view(y, n)
        a, b = a - a[:, :1], b - b[:, :1]
        a, b = a - a.mean(axis=-1, keepdims=True), b - b.mean(axis=-1, keepdims=True)
        result[n - 1:] = divide(np.sum(a * b, axis=-1), np.sqrt(np.sum(a * a, axis=-1) * np.sum(b * b, axis=-1)))
    return result


def zscore(x, n, mean=None, deviation=None):
    mean = rolling(x, n, 'mean') if mean is None else mean
    deviation = std(x, n) if deviation is None else deviation
    return np.where(np.isfinite(mean) & (deviation == 0), 0., divide(x - mean, deviation))


def smooth(x, n, alpha):
    result = np.full(len(x), np.nan)
    starts = np.flatnonzero(np.isfinite(rolling(x, n, 'mean')))
    if len(starts):
        start = starts[0]
        initial = x[start - n + 1:start + 1].mean()
        result[start:] = lfilter([alpha], [1., -(1 - alpha)], x[start:], zi=[(1 - alpha) * initial])[0]
    return result


def calculate(values, dates, options=None, *, return_names=False, initial_liquidity_known=True, return_columns=False):
    if set(options or {}) - DEFAULTS.keys():
        raise ValueError(f'Unknown feature options: {set(options) - DEFAULTS.keys()}.')
    cfg = DEFAULTS | (options or {})
    if any(int(v) != v for v in cfg.values()):
        raise ValueError('Feature windows must be integers.')
    n, short, long, rsi = (int(cfg[k]) for k in ('window', 'short_window', 'long_window', 'rsi_window'))
    if not 1 < short < n < long or rsi < 2:
        raise ValueError('Feature windows require 1 < short < window < long; RSI window >= 2.')
    p, liquidity, volume, fees = np.asarray(values, dtype=float).T
    if not np.isfinite(values).all() or (p <= 0).any() or (liquidity < 0).any():
        raise ValueError('Indicators require finite market rows, positive prices and nonnegative L.')
    if not initial_liquidity_known:
        liquidity = liquidity.copy()
        liquidity[0] = np.nan
    lp = np.log(p)
    returns = np.r_[np.nan, np.diff(lp)]
    rv = rolling(returns * returns, n)
    vol = np.sqrt(rv / n)
    ema = smooth(p, n, 2 / (n + 1))
    change = np.r_[np.nan, np.diff(p)]
    gain = smooth(np.maximum(change, 0.), rsi, 1 / rsi)
    loss = smooth(np.maximum(-change, 0.), rsi, 1 / rsi)
    sma = rolling(p, n, 'mean')
    lag_return = np.r_[np.nan, returns[:-1]]
    # Both vectors use the same n-1 lag pairs, as in the document.
    pairs = n - 1
    squared = returns * returns
    absolute_change = rolling(np.abs(change), n)
    volume_sum, fees_sum = rolling(volume, n), rolling(fees, n)
    liquidity_mean = rolling(liquidity, n, 'mean')
    long_vol_std = std(vol, long)
    data = {}
    def add(group, name, value):
        data[group + ':' + name] = np.broadcast_to(value, p.shape)
    def lag(x, k):
        return np.r_[np.full(min(k, len(x)), np.nan), x[:-k]] if k < len(x) else np.full(len(x), np.nan)
    efficiency = divide(np.abs(p - lag(p, n)), absolute_change)
    efficiency[absolute_change == 0] = 0.
    for k in dict.fromkeys((1, short, n)):
        add('price', f'return_{k}', lp - lag(lp, k))
    for name, value in dict(sma=sma, ema=ema, ema_deviation=divide(p, ema) - 1,
                            ema_slope=np.log(divide(ema, lag(ema, short))) / short,
                            rsi=np.where((gain + loss) == 0, 50., 100 * divide(gain, gain + loss)),
                            price_z=zscore(p, n, mean=sma), autocorrelation=correlation(returns, lag_return, pairs),
                            directional_efficiency=efficiency,
                            mean_deviation=divide(p, sma) - 1).items():
        add('price', name, value)
    for name, value in dict(volatility=vol, variance=rv,
                            volatility_ratio=divide(np.sqrt(rolling(squared, short) / short), vol),
                            long_volatility_ratio=divide(vol, np.sqrt(rolling(squared, long) / long)),
                            close_range=np.log(divide(rolling(p, n, 'max'), rolling(p, n, 'min'))),
                            volatility_of_volatility=long_vol_std,
                            upside_volatility=np.sqrt(rolling(np.maximum(returns, 0.)**2, n, 'mean')),
                            downside_volatility=np.sqrt(rolling(np.minimum(returns, 0.)**2, n, 'mean')),
                            maximum_return=rolling(np.abs(returns), n, 'max'), volatility_z=zscore(vol, long, deviation=long_vol_std)).items():
        add('volatility', name, value)
    for name, value in dict(liquidity=liquidity, liquidity_change=divide(liquidity, lag(liquidity, n)) - 1,
                            liquidity_z=zscore(liquidity, n, mean=liquidity_mean), liquidity_ratio=divide(liquidity, liquidity_mean),
                            rolling_volume=volume_sum, volume_z=zscore(volume, n, mean=volume_sum / n),
                            volume_ratio=divide(volume, volume_sum / n),
                            rolling_fees=fees_sum, fees_z=zscore(fees, n, mean=fees_sum / n),
                            fees_ratio=divide(fees, fees_sum / n),
                            volume_per_liquidity=divide(volume, liquidity), fees_per_liquidity=divide(fees, liquidity)).items():
        add('pool', name, value)
    flow = rolling(divide(fees, liquidity), n)
    for name, value in dict(volume_per_variance=divide(volume_sum, rv),
                            liquidity_adjusted_fees=flow, fees_per_variance=divide(flow, rv)).items():
        add('economic', name, value)
    dates = pd.DatetimeIndex(dates)
    dates = dates.tz_localize('UTC') if dates.tz is None else dates.tz_convert('UTC')
    hour, weekday = dates.hour.to_numpy(), dates.dayofweek.to_numpy()
    for name, value in dict(hour_sin=np.sin(2 * np.pi * hour / 24), hour_cos=np.cos(2 * np.pi * hour / 24),
                            weekday_sin=np.sin(2 * np.pi * weekday / 7), weekday_cos=np.cos(2 * np.pi * weekday / 7),
                            weekend=(weekday >= 5).astype(float)).items():
        add('time', name, value)
    infinite = [name for name, column in data.items() if np.isinf(column).any()]
    if infinite:
        raise FloatingPointError('Nonfinite feature arithmetic: ' + ', '.join(infinite))
    if return_columns:
        return data
    result = np.column_stack(list(data.values()))
    return (result, list(data)) if return_names else result


def identity(options=None):
    cfg = DEFAULTS | (options or {})
    return sha256(json.dumps([FORMULA_VERSION, cfg, FIELDS, sorted(WIDE_COLUMNS)], sort_keys=True).encode()).hexdigest()


def observation_identity(options=None):
    return sha256(json.dumps([identity(options), sorted(EXCLUDED_MARKET), POLICY_NAMES]).encode()).hexdigest()


def storage_columns(matrix, names=None):
    columns = {}
    items = matrix.items() if isinstance(matrix, dict) else zip(names, matrix.T)
    for name, values in items:
        dtype = np.float64 if name in WIDE_COLUMNS else np.float32
        if np.any(np.abs(values) > np.finfo(dtype).max):
            raise FloatingPointError(f'{name} exceeds {np.dtype(dtype).name}; no values were clipped or discarded.')
        columns[name] = values.astype(dtype)
    return columns


def save_json(file, value):
    temporary = file.with_suffix(file.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(file)


def _write_shard(source, target, options):
    summaries = []
    temporary = target.with_suffix('.parquet.tmp')
    with pq.ParquetFile(source) as reader:
        writer = None
        try:
            for group in range(reader.num_row_groups):
                table = reader.read_row_group(group, columns=['path', 'timestamp', *FIELDS], use_threads=False).to_pandas(use_threads=False)
                columns = calculate(table[FIELDS].to_numpy(), table.timestamp, options, return_columns=True)
                # Use the same rounded values for cached data and its scaling statistics.
                stored = storage_columns(columns)
                names = list(stored)
                counts, mean, m2 = np.zeros(len(names), dtype=np.int64), np.zeros(len(names)), np.zeros(len(names))
                for j, column in enumerate(stored.values()):
                    valid = column[np.isfinite(column)].astype(np.float64, copy=False)
                    counts[j] = len(valid)
                    if len(valid):
                        mean[j] = valid.mean()
                        centred = valid - mean[j]
                        m2[j] = np.dot(centred, centred)
                summaries.append((counts, mean, m2))
                columns = {'path': pa.array(table.path)} | {name: pa.array(values) for name, values in stored.items()}
                arrow = pa.table(columns)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, arrow.schema, compression='zstd', compression_level=1,
                                             use_dictionary=False, write_statistics=['path'])
                writer.write_table(arrow, row_group_size=len(table))
        finally:
            if writer is not None:
                writer.close()
    stats = target.with_suffix('.npz')
    with stats.with_suffix('.npz.tmp').open('wb') as file:
        np.savez_compressed(file, counts=np.array([s[0] for s in summaries]),
                            means=np.array([s[1] for s in summaries]), m2=np.array([s[2] for s in summaries]))
    temporary.replace(target)
    stats.with_suffix('.npz.tmp').replace(stats)
    return len(summaries), names


def prepare(ctx, folder, *, workers=4, options=None, synthetic=True, use_cache=True, verbose=True):
    """Prepare every saved synthetic path, independently of the training subset."""
    folder = Path(folder)
    if int(workers) != workers or workers < 1:
        raise ValueError('Feature workers must be a positive integer.')
    key = identity(options)
    folder.mkdir(parents=True, exist_ok=True)
    if synthetic:
        destination = folder / 'synthetic'
        destination.mkdir(exist_ok=True)
        manifest_file = destination / 'manifest.json'
        manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
        original_identity = manifest.get('identity')
        if FORMULA_VERSION == 1 and manifest.get('identity') == LEGACY_DEFAULT_ID and (DEFAULTS | (options or {})) == DEFAULTS:
            manifest['identity'] = key
        if manifest.get('identity') != key or manifest.get('generation') != ctx['source']['generate']['key']:
            manifest = dict(identity=key, generation=ctx['source']['generate']['key'], shards={})
        pending = []
        total = ctx["settings"].get("paths")
        counted = 0
        for source in sorted((ctx['folder'] / 'trajectories').glob('*.parquet')):
            target = destination / source.name
            previous = manifest['shards'].get(source.name, {})
            files = [target, target.with_suffix('.npz')]
            stale = (not use_cache or previous.get('source') != stamp(source) or not all(
                p.exists() and previous.get(p.suffix) == stamp(p) for p in files))
            if stale or total is None:
                with pq.ParquetFile(source) as reader:
                    count = reader.num_row_groups
                counted += count
                if stale:
                    pending.append((source, target, count))
        if total is None:
            total = counted
        with tqdm(total=total, initial=total - sum(p[2] for p in pending), desc='Market features', unit='path', disable=not pending) as bar:
            def commit(source, target, result):
                count, names = result
                manifest['columns'] = names
                manifest['shards'][source.name] = dict(source=stamp(source), **{
                    p.suffix: stamp(p) for p in [target, target.with_suffix('.npz')]})
                save_json(manifest_file, manifest)
                bar.update(count)
            if workers == 1 or len(pending) < 2:
                for source, target, _ in pending:
                    commit(source, target, _write_shard(source, target, options))
            else:
                with ProcessPoolExecutor(max_workers=min(int(workers), len(pending)), mp_context=multiprocessing.get_context('spawn')) as executor:
                    futures = {executor.submit(_write_shard, source, target, options): (source, target)
                               for source, target, _ in pending}
                    try:
                        for future in as_completed(futures):
                            commit(*futures[future], future.result())
                    except BaseException:
                        for future in futures:
                            future.cancel()
                        raise
        if pending or original_identity != key:
            save_json(manifest_file, manifest)
        if not pending and verbose:
            print(f'Market features: cached {total:,} paths')
    real = HistoricalMarkets(ctx)
    destination = folder / 'history'
    destination.mkdir(exist_ok=True)
    for i, source in enumerate(real.sources):
        target = destination / f'{source}.npy'
        manifest_file = destination / f'{source}.json'
        expected = dict(identity=key, prepare=ctx['source']['prepare'], rows=len(real.get(i)))
        previous = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
        if FORMULA_VERSION == 1 and previous.get('inputs', {}).get('identity') == LEGACY_DEFAULT_ID and (DEFAULTS | (options or {})) == DEFAULTS:
            previous['inputs']['identity'] = key
        if not use_cache or previous.get('inputs') != expected or not target.exists() or previous.get('file') != stamp(target):
            temporary = target.with_suffix('.tmp')
            with temporary.open('wb') as file:
                np.save(file, calculate(real.get(i), real.dates(i), options, initial_liquidity_known=False))
            temporary.replace(target)
            save_json(manifest_file, dict(inputs=expected, file=stamp(target)))
    return folder


def prepare_groups(generator, groups, folder, *, workers=4, options=None, verbose=True):
    from clmm_rl.markets import context

    for index, (asset, fee_bps) in enumerate(groups):
        prepare(context(generator, asset, fee_bps), folder, workers=workers, options=options,
                synthetic=index == 0, verbose=verbose)


class FeaturedMarkets:
    """Read prepared columns; fit their scaling on selected synthetic paths only."""
    def __init__(self, base, folder, groups=GROUPS, options=None, scaler=None, cache_gb=2.):
        self.base, self.folder, self.options = base, Path(folder), DEFAULTS | (options or {})
        self.groups = tuple(groups)
        if set(groups) - set(GROUPS):
            raise ValueError(f'Feature groups must belong to {GROUPS}.')
        _, names = calculate(np.ones((2, 4)), pd.date_range('2000', periods=2, freq='h'), self.options, return_names=True)
        self.columns = [i for i, name in enumerate(names)
                        if name.split(':')[0] in groups and name not in EXCLUDED_MARKET]
        self.feature_names = [names[i] for i in self.columns]
        self.policy_features = 'policy' in groups
        self.reader = Shards(folder, 'synthetic', base.shards.shard_paths) if hasattr(base, 'shards') else None
        self.real_folder = self.folder / 'history'
        if scaler is None:
            if self.reader is None:
                raise ValueError('Historical features require synthetic training scales.')
            counts, means, m2 = [], [], []
            for number in np.unique(base.path_ids // base.shards.shard_paths):
                offsets = base.path_ids[base.path_ids // base.shards.shard_paths == number] % base.shards.shard_paths
                with np.load(self.folder / 'synthetic' / f'{number:05d}.npz') as stats:
                    counts.append(stats['counts'][offsets]); means.append(stats['means'][offsets]); m2.append(stats['m2'][offsets])
            counts, means, m2 = map(np.concatenate, (counts, means, m2))
            total = counts.sum(axis=0)
            mean = np.divide((counts * means).sum(axis=0), total, out=np.zeros(len(names)), where=total > 0)
            variance = np.divide((m2 + counts * (means - mean)**2).sum(axis=0), total,
                                 out=np.zeros(len(names)), where=total > 0)
            scale = np.sqrt(variance)
            scale[scale == 0] = 1.
            scaler = dict(mean=mean.tolist(), scale=scale.tolist())
        self.scaler = scaler
        self.mean = np.asarray(scaler['mean'])[self.columns]
        self.scale = np.asarray(scaler['scale'])[self.columns]
        self.cache_index, self.cache_values = None, None
        if not np.isfinite(cache_gb) or cache_gb < 0:
            raise ValueError('cache_gb must be nonnegative and finite.')
        self.memory, self.memory_bytes, self.memory_limit = OrderedDict(), 0, int(cache_gb * 1024**3)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __len__(self):
        return len(self.base)

    def features(self, index):
        if self.cache_index != index:
            if index in self.memory:
                self.memory.move_to_end(index)
                self.cache_values = self.memory[index][0]
                self.cache_index = index
                return self.cache_values
            if self.reader is not None:
                frame = self.reader.read(self.base.path_ids[index], self.feature_names).iloc[:self.base.steps + 1]
                values = frame[self.feature_names].to_numpy()
            else:
                matrix = np.load(self.real_folder / f'{self.base.sources[index]}.npy', mmap_mode='r')
                values = matrix[:, self.columns]
            scaled = (values.astype(np.float64, copy=False) - self.mean) / self.scale
            if np.isinf(scaled).any() or np.any(np.abs(scaled) > np.finfo(np.float32).max):
                raise FloatingPointError('Normalized inputs exceed float32; check the saved training scales.')
            self.cache_values = scaled.astype(np.float32)
            self.cache_index = index
            entry = (self.cache_values, self.base.get(index), self.base.dates(index))
            self.cache_entry(index, entry)
        return self.cache_values

    def cache_entry(self, key, entry):
        size = sum(a.nbytes for a in entry)
        if size <= self.memory_limit:
            if key in self.memory:
                self.memory_bytes -= sum(a.nbytes for a in self.memory.pop(key))
            while self.memory_bytes + size > self.memory_limit:
                _, old = self.memory.popitem(last=False)
                self.memory_bytes -= sum(a.nbytes for a in old)
            self.memory[key] = entry
            self.memory_bytes += size

    def get(self, index):
        return self.memory[index][1] if index in self.memory else self.base.get(index)

    def dates(self, index):
        return self.memory[index][2] if index in self.memory else self.base.dates(index)

    def close(self):
        self.memory.clear()
        self.memory_bytes = 0
        self.cache_index = self.cache_values = None
        if self.reader is not None:
            self.reader.close()
        self.base.close() if hasattr(self.base, 'close') else None
