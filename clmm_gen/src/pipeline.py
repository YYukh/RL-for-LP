"""Resumable production of the shared-library dataset, validation and tau-reset results."""

from pathlib import Path
from hashlib import sha256
import json
import pickle
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm.auto import tqdm

from . import generator as gen
from . import market_data as data
from .market_data import fixed_tvl_history

SCHEMA = 4
MARKET_FIELDS = ['price', 'liquidity', 'volume', 'fees', 'fee_growth']


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def save_pickle(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as file:
        pickle.dump(value, file, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def load_pickle(path):
    with Path(path).open('rb') as file:
        return pickle.load(file)


def save_frame(path, frame):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def manifest(output):
    run = json.loads((Path(output) / 'manifest.json').read_text())
    if run.get('schema') != SCHEMA:
        raise ValueError('This output belongs to the old per-pool pipeline. Run prepare in a new output folder.')
    return run


def cache(output):
    return Path(output).parent / '.cache' / Path(output).name


# Exact source digests for the schema-4 data generated before packaging.
# Any subsequent change produces a new digest and invalidates the affected stage.
_PACKAGED_DIGESTS = {
    '07232df5ab7e5a048247610c2fd228a6d2f33c1cfb16083cf60782050c277ffa':
        'c2f76d2188aaa99b8a53634ecb70b561a2d553df848a9eb759fe394ee840b11a',
    '57d6044c72e0db57b6973d31aec481424f3d9e2e7fd0f19587944d1141bf2cdf':
        'e6520cdc4d30db47d6dba33da2616e72131a8f6c075e0ef37a853959e50a59b3',
    'dd9acdfbc824ae4951ed14bfdca336c9bdd48d70964aa1a4ec0483e1eb7587e1':
        '7fab6cc8f790bd0cfc5a86679bbec8be2cf70df99bb2d91afd033b21241790c7',
    'd97e9b469818d8c2f3e40cad3b51707463fc863f668cee3c2662e12fe4c7ee54':
        '08a10df8f1403b4223d60150041834920dd3f90c1d4e715bffc1aa5786df9763',
    '539fbb6ace6efdfdd01a2198d73a5a3214efb351f2f048dd775284576e9a9566':
        '1f7a16efe4a26f74c8a21329c1401813618f9d1a19ecfee09a8a9c83acd6c127',
    'fe9763cd856378e8a9852c5bd5785880178162317032f3220ef7980f07631ed7':
        '74b4e9b86c039b1f99eb0baf655b8af55e4bdf7c986c92debc2a4c048555f802',
}


def source_hash(names):
    digest = sha256()
    for name in names:
        digest.update(Path(__file__).with_name(name).read_bytes())
    key = digest.hexdigest()
    return _PACKAGED_DIGESTS.get(key, key)


def signature(*values):
    return sha256(json.dumps(json_safe(values), sort_keys=True).encode()).hexdigest()


def stamp(path):
    info = Path(path).stat()
    return [info.st_size, info.st_mtime_ns]


def ready(run, stage, key, output, names, force=False):
    artifact = run.get('artifacts', {}).get(stage, {})
    return (not force and run['settings'].get('use_cache', True) and artifact.get('key') == key
            and all((Path(output) / name).is_file() and artifact.get('files', {}).get(name) == stamp(Path(output) / name)
                    for name in names))


def commit(run, stage, key, output, names, started):
    run.setdefault('artifacts', {})[stage] = dict(key=key, files={name: stamp(Path(output) / name) for name in names},
                                                seconds=time.perf_counter() - started)
    save_json(Path(output) / 'manifest.json', run)


class FrameWriter:
    def __init__(self, path):
        self.path, self.writer = Path(path), None
        self.temporary = self.path.with_suffix('.parquet.tmp')

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return self

    def write(self, frame, **metadata):
        frame = frame.copy(deep=False); frame.attrs = {}
        for name, value in metadata.items():
            frame[name] = value
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if self.writer is None:
            floats = [name for name in frame if pd.api.types.is_float_dtype(frame[name])]
            self.writer = pq.ParquetWriter(self.temporary, table.schema, compression='zstd',
                                           use_dictionary=list(metadata), use_byte_stream_split=floats)
        self.writer.write_table(table, row_group_size=len(frame))

    def __exit__(self, kind, *args):
        if self.writer is not None:
            self.writer.close()
            if kind is None:
                self.temporary.replace(self.path)
            else:
                self.temporary.unlink(missing_ok=True)


def prune(folder, count, suffix):
    folder = Path(folder)
    if folder.exists():
        for path in folder.glob('*' + suffix):
            if path.stem.isdigit() and int(path.stem) >= count:
                path.unlink()


def path_frames(path):
    files = sorted(Path(path).glob('*.parquet')) if Path(path).is_dir() else [Path(path)]
    for name in files:
        file = pq.ParquetFile(name)
        try:
            for group in range(file.num_row_groups):
                yield file.read_row_group(group, use_threads=False).to_pandas()
        finally:
            file.close()


def load_dataset(output):
    output = Path(output); run = manifest(output)
    histories = data.unflatten(pd.read_parquet(output / 'history.parquet'))
    return dict(pools=pd.DataFrame(run['pools']).set_index('code'), history=histories,
                batches=pd.read_parquet(output / 'batches.parquet').set_index('segment'),
                audit=pd.DataFrame(run['audit']).set_index('code'))


def prepare(folder, output, selections=None, config=None, force=False):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    cfg = gen.settings(**(config or {}))
    pools = data.pool_table(selections)
    input_path = Path(folder) / 'dex_pool_hour_data_raw.csv'
    fields = ['holdout_start', 'batch_steps', 'train_fraction', 'seed']
    key = signature(stamp(input_path), stamp(Path(folder) / 'dex_uni_pool_registry.csv'),
                    pools.reset_index().to_dict('records'), {k: cfg[k] for k in fields},
                    source_hash(['market_data.py', 'generator.py']))
    previous = manifest(output) if (output / 'manifest.json').exists() else None
    if previous and ready(previous, 'prepare', key, output, ['history.parquet', 'batches.parquet'], force):
        previous['settings'] = cfg; save_json(output / 'manifest.json', previous)
        print('History and batch split: cached')
        return
    started = time.perf_counter()
    dataset = gen.prepare(folder, cfg, selections)
    train_data = data.flatten({code: frame.loc[frame.split.ne('holdout')] for code, frame in dataset['history'].items()})
    train_key = sha256(pd.util.hash_pandas_object(train_data, index=False).to_numpy().tobytes()).hexdigest()
    preserved = previous if previous and previous.get('train_key') == train_key else {}
    run = dict(schema=SCHEMA, settings=cfg, train_key=train_key, preparation_source=source_hash(['market_data.py', 'generator.py']), pools=dataset['pools'].reset_index().to_dict('records'),
               audit=dataset['audit'].reset_index().to_dict('records'), artifacts=preserved.get('artifacts', {}))
    for name in ['generation_shards', 'backtest_shards', 'calibration']:
        if name in preserved:
            run[name] = preserved[name]
    save_frame(output / 'history.parquet', data.flatten(dataset['history']))
    save_frame(output / 'batches.parquet', dataset['batches'].reset_index())
    commit(run, 'prepare', key, output, ['history.parquet', 'batches.parquet'], started)
    for code, row in dataset['audit'].iterrows():
        splits = dataset['batches'].loc[dataset['batches'].source_pool.eq(code)].groupby('split').hours.sum()
        print(f"{code}: {row.usable_hours:,} usable hours; train {splits.get('train', 0):,}, "
              f"validation {splits.get('validation', 0):,}, holdout {splits.get('holdout', 0):,}; "
              f"leading zero-volume hours removed {int(row.leading_zero_volume_hours):,}; "
              f"calibration TVL ${row.calibration_tvl:,.2f}")


def _calibration_key(run):
    cfg = run['settings']
    fields = ['window', 'bucket_width', 'tolerance', 'k', 'bridge_steps', 'bridge_paths', 'seed', 'clusters']
    return signature(run['train_key'], run['pools'], {k: cfg[k] for k in fields},
                     source_hash(['market_data.py', 'hourly_generator.py', 'generator.py', 'liquidity.py', 'intrahour.py', 'jump_diffusion.py', 'prices.py']))


def calibrate(output, force=False):
    output = Path(output); run = manifest(output); cfg = run['settings']
    if run.get('preparation_source') != source_hash(['market_data.py', 'generator.py']):
        raise ValueError('History preparation code changed. Run prepare before calibrating again.')
    key = _calibration_key(run)
    file = cache(output) / 'library.pkl'
    old = run.get('artifacts', {}).get('calibrate', {})
    if not force and cfg['use_cache'] and old.get('key') == key and file.exists() and old.get('library_stamp') == stamp(file):
        for row in run['calibration']['by_source']:
            print(f"{row['source_pool']}: success rate {row['success_rate']:.1%} (cached)")
        return
    started = time.perf_counter()
    bank = gen.fit(load_dataset(output), cfg)
    save_pickle(file, bank)
    commit(run, 'calibrate', key, output, [], started)
    run['artifacts']['calibrate']['library_stamp'] = stamp(file)
    run['calibration'] = dict(profiles=len(bank['profiles']), calibrated=int(bank['profiles'].success.sum()),
                              contexts=len(bank['contexts']), history_order=bank['profiles'].attrs['history_order'],
                              fit_end=bank['fit_end'], holdout_start=bank['holdout_start'],
                              by_source=gen.calibration_summary(bank['profiles']).reset_index().to_dict('records'))
    save_json(output / 'manifest.json', run)


def _generation_key(run):
    cfg = run['settings']
    fields = ['paths', 'dataset_steps', 'asset_weights', 'tvl_grid', 'stress_share', 'jump_scale', 'seed',
              'window', 'batch_steps', 'k', 'bridge_steps', 'shard_paths']
    return signature(run['artifacts']['calibrate']['key'], {k: cfg[k] for k in fields},
                     source_hash(['generator.py', 'hourly_generator.py', 'liquidity.py', 'intrahour.py', 'jump_diffusion.py',
                                  'generation_pool.py', '_compiled.py', 'numerics.pyx', 'numerics.pyxbld']))


def _return_rows(counts, asset, fee, cohort, source=''):
    return [dict(asset=asset, fee_bps=int(fee), cohort=cohort, source_pool=source, bin=int(k), count=int(v))
            for k, v in counts.items()]


def _evaluation_key(run):
    return signature('registry', run['artifacts']['prepare']['key'], source_hash(['market_data.py']))


def _historical_metrics(dataset, cfg):
    dataset = fixed_tvl_history(dataset)
    return pd.concat([gen.real_batches(dataset, split, cfg) for split in ['train', 'validation']],
                     ignore_index=True)


def generate(output, force=False):
    output = Path(output); run = manifest(output); cfg = run['settings']
    if run.get('artifacts', {}).get('calibrate', {}).get('key') != _calibration_key(run):
        raise ValueError('Run calibrate for the current train data and settings before generation.')
    key = _generation_key(run)
    shard_count = (cfg['paths'] + cfg['shard_paths'] - 1) // cfg['shard_paths']
    shard_names = [f'trajectories/{i:05d}.parquet' for i in range(shard_count)]
    names = [*shard_names, 'scenarios.parquet', 'validation.parquet', 'returns.parquet']
    if ready(run, 'generate', key, output, names, force):
        print(f"Yearly trajectories: cached ({cfg['paths']:,})")
        return
    library_file = cache(output) / 'library.pkl'
    if not library_file.exists() or run['artifacts']['calibrate'].get('library_stamp') != stamp(library_file):
        raise ValueError('Train library is missing or changed; run calibrate before generation.')
    bank = load_pickle(library_file)
    plan = gen.scenario_plan(bank, cfg)
    started = time.perf_counter(); completed = run.setdefault('generation_shards', {})
    summaries = []
    with gen.generation_pool(bank, cfg, columns=MARKET_FIELDS) as runner, \
            tqdm(total=len(plan), desc='Yearly paths', unit='path') as progress:
        for i, name in enumerate(shard_names):
            part = plan.iloc[i * cfg['shard_paths']:(i + 1) * cfg['shard_paths']]
            summary_file = cache(output) / 'generation' / f'{i:05d}.pkl'
            prior = completed.get(str(i), {})
            cached = (not force and cfg['use_cache'] and prior.get('key') == key
                      and (output / name).exists() and prior.get('file') == stamp(output / name)
                      and summary_file.exists() and prior.get('summary') == stamp(summary_file))
            if cached:
                summaries.append(load_pickle(summary_file))
                progress.update(len(part))
                continue
            records, returns = [], []
            with FrameWriter(output / name) as writer:
                for market, _, metrics, counts in gen.generate(bank, part, cfg, progress=False, runner=runner):
                    meta = {k: market.attrs[k] for k in ['path', 'asset', 'fee_bps', 'tvl', 'is_stress']}
                    writer.write(market[MARKET_FIELDS].reset_index(), **meta)
                    records.append(metrics)
                    cohort = 'jump' if meta['is_stress'] else 'ordinary'
                    returns.extend(_return_rows(counts, meta['asset'], meta['fee_bps'], cohort))
                    progress.update(1)
            density = pd.DataFrame(returns).groupby(['asset', 'fee_bps', 'cohort', 'source_pool', 'bin'], as_index=False)['count'].sum()
            summary = dict(metrics=pd.DataFrame(records), returns=density)
            save_pickle(summary_file, summary); summaries.append(summary)
            completed[str(i)] = dict(key=key, file=stamp(output / name), summary=stamp(summary_file))
            save_json(output / 'manifest.json', run)
    metrics = pd.concat([part['metrics'] for part in summaries], ignore_index=True)
    diagnostics = ['jump_count', 'has_jumps', 'positive_jumps', 'negative_jumps', 'mean_jump', 'max_up_jump',
                   'max_down_jump', 'expected_jump_count', 'min_close_return', 'max_close_return', 'close_return_q01', 'close_return_q99']
    plan = plan.join(metrics.set_index('path')[diagnostics])
    save_frame(output / 'scenarios.parquet', plan.reset_index())
    ordinary = metrics.loc[~metrics.is_stress].drop(columns=diagnostics)
    validation = pd.concat([_historical_metrics(load_dataset(output), cfg), ordinary], ignore_index=True)
    validation.attrs['generation_key'] = key
    validation.attrs['historical_tvl_key'] = _evaluation_key(run)
    save_frame(output / 'validation.parquet', validation)
    historical = gen.historical_counts(load_dataset(output), bank)
    density = pd.concat([historical, *(part['returns'] for part in summaries)], ignore_index=True)
    density = density.groupby(['asset', 'fee_bps', 'cohort', 'source_pool', 'bin'], as_index=False)['count'].sum()
    save_frame(output / 'returns.parquet', density)
    prune(output / 'trajectories', shard_count, '.parquet')
    prune(cache(output) / 'generation', shard_count, '.pkl')
    run['generation_shards'] = {str(i): completed[str(i)] for i in range(shard_count)}
    commit(run, 'generate', key, output, names, started)


def validate(output, force=False):
    output = Path(output); run = manifest(output); cfg = run['settings']
    if 'generate' not in run.get('artifacts', {}):
        raise ValueError('Generate yearly paths first; validation reuses their selected observation intervals.')
    if run['artifacts']['generate']['key'] != _generation_key(run):
        raise ValueError('Run generate for the current settings before validation.')
    key = signature(run['artifacts']['generate']['key'], cfg['bootstrap_repeats'], cfg['bootstrap_batches'],
                    source_hash(['generator.py']), _evaluation_key(run))
    if ready(run, 'validate', key, output, ['validation.parquet'], force):
        _refresh_historical_backtests(output, run)
        print('Calendar-batch quality validation: cached'); return
    started = time.perf_counter()
    frame = pd.read_parquet(output / 'validation.parquet')
    attributes = frame.attrs.copy()
    frame.attrs = {}
    if attributes.get('historical_tvl_key') != _evaluation_key(run):
        historical = _historical_metrics(load_dataset(output), cfg)
        frame = pd.concat([historical, frame.loc[frame.series.eq('synthetic')]], ignore_index=True)
    frame.attrs = dict(attributes, historical_tvl_key=_evaluation_key(run))
    rows = frame.loc[frame.split.eq('validation') & ~frame.is_stress]
    pools = pd.DataFrame(run['pools']).set_index('code')
    frame.attrs['bootstrap'] = json_safe(gen.bootstrap(rows, gen.QUALITY, pools, cfg).to_dict('records'))
    save_frame(output / 'validation.parquet', frame)
    # Historical evaluation can change without regenerating synthetic paths.
    run['artifacts']['generate']['files']['validation.parquet'] = stamp(output / 'validation.parquet')
    commit(run, 'validate', key, output, ['validation.parquet'], started)
    _refresh_historical_backtests(output, run)
    print(f"Resampling: {cfg['bootstrap_repeats']} sets of {cfg['bootstrap_batches']} calendar batches")
    print(pd.DataFrame(frame.attrs['bootstrap'])[['series', 'metric', 'mean', 'lo', 'hi']].to_string(index=False))


def _backtest_key(run):
    cfg = run['settings']
    return signature(run['artifacts']['generate']['key'], cfg['taus'], cfg['initial_balance'],
                     source_hash(['tau_backtest.py', 'generation_pool.py', '_compiled.py', 'numerics.pyx', 'numerics.pyxbld']))


def _refresh_historical_backtests(output, run):
    artifact = run.get('artifacts', {}).get('backtest')
    if not artifact:
        return
    if not ready(run, 'backtest', _backtest_key(run), output, artifact['files']):
        return
    file = Path(output) / 'strategy_metrics.parquet'
    metadata = pq.read_schema(file).metadata or {}
    attributes = json.loads(metadata.get(b'PANDAS_ATTRS', b'{}'))
    if attributes.get('historical_tvl_key') == _evaluation_key(run):
        return
    from . import tau_backtest as tau
    metrics = pd.read_parquet(file)
    attributes = metrics.attrs.copy()
    metrics.attrs = {}
    historical, history_curves = tau.solve_history(fixed_tvl_history(load_dataset(output)), run['settings'])
    curves = tau.CurveSummary()
    for asset, fee, tvl, source, width, nav, weight in history_curves:
        curves.add('weekly', 'historical', asset, fee, tvl, source, width, nav, weight)
    result = pd.concat([historical, metrics.loc[metrics.series.eq('synthetic')]], ignore_index=True)
    result.attrs = dict(attributes, historical_tvl_key=_evaluation_key(run),
                        curves=[row for row in attributes.get('curves', []) if row['series'] == 'synthetic']
                               + curves.records())
    save_frame(file, result)
    artifact['files']['strategy_metrics.parquet'] = stamp(file)
    save_json(Path(output) / 'manifest.json', run)
    print('Historical tau-reset reference updated at registry TVL; synthetic backtests reused.')


def backtest(output, force=False):
    from . import tau_backtest as tau
    output = Path(output); run = manifest(output); cfg = run['settings']
    if 'generate' not in run.get('artifacts', {}):
        raise ValueError('Generate the yearly dataset before running backtests.')
    if run['artifacts']['generate']['key'] != _generation_key(run):
        raise ValueError('Run generate for the current settings before backtests.')
    plan = pd.read_parquet(output / 'scenarios.parquet').set_index('path')
    key = _backtest_key(run)
    count = (len(plan) + cfg['shard_paths'] - 1) // cfg['shard_paths']
    names = [*[f'equity/{i:05d}.parquet' for i in range(count)], 'strategy_metrics.parquet']
    if ready(run, 'backtest', key, output, names, force):
        _refresh_historical_backtests(output, run)
        print(f"Backtests: cached ({len(plan):,} paths × {len(cfg['taus'])} taus)"); return
    started = time.perf_counter(); summaries = []; completed = run.setdefault('backtest_shards', {})
    with tau.backtest_pool(plan, cfg) as runner, \
            tqdm(total=len(plan), desc='Backtests', unit='path') as progress:
        for i in range(count):
            name = f'equity/{i:05d}.parquet'; file = output / f'trajectories/{i:05d}.parquet'
            summary_file = cache(output) / 'backtests' / f'{i:05d}.pkl'
            prior = completed.get(str(i), {})
            cached = (not force and cfg['use_cache'] and prior.get('key') == key and (output / name).exists()
                      and prior.get('file') == stamp(output / name) and summary_file.exists()
                      and prior.get('summary') == stamp(summary_file))
            if cached:
                summaries.append(load_pickle(summary_file))
                progress.update(min(cfg['shard_paths'], len(plan) - i * cfg['shard_paths']))
                continue
            curves, records = tau.CurveSummary(), []
            jobs = tau.ordered_backtests(file, plan, cfg, runner=runner)
            with FrameWriter(output / name) as writer:
                for path, dates, annual, weekly, rows, sampled in jobs:
                    record = plan.loc[path]
                    number, asset, fee = int(path), record.asset, int(record.fee_bps)
                    tvl, stress = float(record.tvl), bool(record.is_stress)
                    for j, width in enumerate(cfg['taus']):
                        writer.write(pd.DataFrame(dict(timestamp=dates, net_balance=annual[j])), path=number, tau=int(width),
                                     asset=asset, fee_bps=fee, tvl=tvl, is_stress=stress)
                        curves.add('annual', 'synthetic', asset, fee, tvl, '', width, sampled[j])
                        for episode in weekly:
                            curves.add('weekly', 'synthetic', asset, fee, tvl, '', width,
                                       episode[j] / cfg['initial_balance'], 1 / len(weekly))
                    records.extend(rows)
                    progress.update(1)
            summary = dict(metrics=pd.DataFrame(records), curves=curves)
            save_pickle(summary_file, summary); summaries.append(summary)
            completed[str(i)] = dict(key=key, file=stamp(output / name), summary=stamp(summary_file))
            save_json(output / 'manifest.json', run)
    historical, history_curves = tau.solve_history(fixed_tvl_history(load_dataset(output)), cfg)
    curves = tau.CurveSummary()
    for part in summaries:
        curves.merge(part['curves'])
    for asset, fee, tvl, source, width, nav, weight in history_curves:
        curves.add('weekly', 'historical', asset, fee, tvl, source, width, nav, weight)
    metrics = pd.concat([historical, *(part['metrics'] for part in summaries)], ignore_index=True)
    metrics.attrs['curves'] = json_safe(curves.records())
    metrics.attrs['generation_key'] = run['artifacts']['generate']['key']
    metrics.attrs['historical_tvl_key'] = _evaluation_key(run)
    save_frame(output / 'strategy_metrics.parquet', metrics)
    prune(output / 'equity', count, '.parquet')
    prune(cache(output) / 'backtests', count, '.pkl')
    run['backtest_shards'] = {str(i): completed[str(i)] for i in range(count)}
    commit(run, 'backtest', key, output, names, started)
