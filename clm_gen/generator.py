"""One shared train library; independent yearly paths and held-out weekly validation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2
from tqdm.auto import tqdm

from . import hourly_generator as core
from . import market_data as data
from .jump_diffusion import estimate_jump_returns, jump_metrics, close_return_counts
from .prices import price_features, estimate_gbm_returns
from .generation_pool import TaskPool
from ._compiled import kernel

DEFAULTS = dict(
    holdout_start='2026-01-01', train_fraction=.8, batch_steps=168, window=24,
    bucket_width={'ETH': 10., 'BTC': 100.}, tolerance=.05, k=5,
    bridge_steps=12, bridge_paths=16, seed=42, workers=8,
    paths=100_000, dataset_steps=8760, asset_weights={'ETH': .5, 'BTC': .5},
    tvl_grid=[1e6, 5e6, 10e6, 20e6, 30e6, 50e6, 70e6, 100e6, 120e6, 150e6],
    stress_share=.05, jump_scale={'ETH': 2., 'BTC': 3.5}, clusters=3,
    taus=[5, 10, 20, 40, 80], initial_balance=1_000_000.,
    bootstrap_repeats=500, bootstrap_batches=50, shard_paths=1000, use_cache=True,
)
QUALITY = ['daily_volume_tvl', 'daily_fee_growth', 'median_liquidity_base', 'daily_volume_tvl_cv']
STATE = ['annual_volatility', 'absolute_return', 'log_range', 'turnover', 'depth']


def settings(**overrides):
    import copy
    result = copy.deepcopy(DEFAULTS)
    result.update(overrides)
    if result['dataset_steps'] < result['batch_steps'] or result['batch_steps'] % result['window']:
        raise ValueError('A path must contain a complete batch; batches must contain whole profile windows.')
    if result['paths'] < 1 or int(result['paths']) != result['paths']:
        raise ValueError('paths must be a positive integer.')
    if (not 0 <= result['stress_share'] <= 1 or result['workers'] < 1
            or result['shard_paths'] < 1 or not 0 < result['train_fraction'] < 1):
        raise ValueError('Invalid stress share, worker count, shard size or train fraction.')
    grid = np.asarray(result['tvl_grid'], dtype=float)
    if not len(grid) or len(np.unique(grid)) != len(grid) or not np.isfinite(grid).all() or (grid <= 0).any():
        raise ValueError('TVL grid must contain distinct positive finite values.')
    weights = np.asarray(list(result['asset_weights'].values()), dtype=float)
    if (weights < 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError('Asset weights must be nonnegative and sum to one.')
    return result


def prepare(folder, config=None, selections=None):
    config = settings(**(config or {}))
    pools = data.load_registry(folder, data.pool_table(selections))
    missing = {asset for asset, weight in config['asset_weights'].items() if weight > 0} - set(pools.asset)
    if missing:
        raise ValueError(f'No source pools for requested assets: {sorted(missing)}')
    history, audit = data.load_history(folder, pools)
    history, batches = data.split_batches(history, config['batch_steps'], config['train_fraction'],
                                          config['holdout_start'], config['seed'])
    for code, frame in history.items():
        training = frame.loc[frame.split.eq('train')]
        audit.loc[code, 'train_last_tvl'] = float(training.tvl.iloc[-1]) if len(training) else np.nan
        audit.loc[code, 'calibration_tvl'] = float(pools.loc[code, 'tvl_usd'])
        for split in ['train', 'validation']:
            eligible = batches.source_pool.eq(code) & batches.split.eq(split) & batches.hours.ge(config['window'])
            audit.loc[code, split + '_batches'] = batches.loc[eligible, 'calendar_batch'].nunique()
    dataset = dict(pools=pools, history=history, batches=batches, audit=audit)
    check_batches(dataset, config)
    return dataset


def check_batches(dataset, config):
    pools, batches = dataset['pools'], dataset['batches']
    expected = set(zip(pools.asset, pools.fee_bps))
    for split in ['train', 'validation']:
        sources = batches.loc[batches.hours.ge(config['window']) & batches.split.eq(split), 'source_pool']
        available = pools.loc[pools.index.isin(sources)]
        missing = expected - set(zip(available.asset, available.fee_bps))
        if missing:
            groups = ', '.join(f'{asset} / {fee / 10000:g}%' for asset, fee in sorted(missing))
            raise ValueError(f'No complete {config["window"]}-hour profile windows in {split} for {groups}.')


def batch_metrics(parts, pool, tvl=None):
    if isinstance(parts, pd.DataFrame):
        parts = [parts]
    frame = parts[0] if len(parts) == 1 else pd.concat([parts[0].iloc[:1], *(part.iloc[1:] for part in parts)])
    tvl = float(frame.tvl.iloc[0]) if tvl is None else float(tvl)
    depth = frame.copy(deep=False)
    depth['liquidity'] = frame.liquidity / 10.**((pool.decimals0 + pool.decimals1) / 2)
    metrics = dict(**core.horizon_metrics(frame, tvl), **core.fee_growth_metrics(frame),
                   **core.pool_metrics(depth, tvl, 1e6))
    if len(parts) == 1:
        feature = price_features(frame.price)
        volatility, change = feature['volatility'], feature['return']
    else:
        returns = np.concatenate([np.diff(np.log(part.price.to_numpy())) for part in parts])
        volatility, change = returns.std(), np.expm1(returns.sum())
        metrics['max_L_log_change'] = max(np.abs(np.diff(np.log(part.liquidity.to_numpy()))).max() for part in parts)
    metrics.update(annual_volatility=volatility * np.sqrt(8760),
                   absolute_return=abs(change),
                   log_range=float(np.log(frame.high.iloc[1:].max() / frame.low.iloc[1:].min())),
                   turnover=float(np.log1p(metrics['daily_volume_tvl'])),
                   depth=float(np.log1p(np.median(depth.liquidity.iloc[1:] * np.sqrt(frame.price.iloc[1:]) / tvl))))
    return metrics


def real_batches(dataset, split, config):
    rows = []
    origin = pd.Timestamp('1970-01-05', tz='UTC')
    for batch, code, calendar, parts in data.batch_frames(dataset['history'], dataset['batches'], split, config['window']):
        pool = dataset['pools'].loc[code]
        start = origin + pd.Timedelta(hours=calendar * config['batch_steps'])
        ranges = [(int((part.index[0] - start).total_seconds() // 3600),
                   int((part.index[-1] - start).total_seconds() // 3600)) for part in parts]
        rows.append(dict(batch=batch, path=-1, source_pool=code, asset=pool.asset, fee_bps=int(pool.fee_bps),
                         series='historical', split=split, is_stress=False,
                         calendar_batch=calendar, observation_ranges=ranges,
                         **batch_metrics(parts, pool)))
    return pd.DataFrame(rows)


def _state(frame):
    return frame[STATE].to_numpy(dtype=float)


def fit_clusters(train, count, seed):
    models = {}
    for asset, rows in train.groupby('asset', sort=True):
        values = _state(rows)
        center, scale = values.mean(axis=0), values.std(axis=0)
        scale[scale == 0] = 1.
        z = (values - center) / scale
        n = min(count, len(np.unique(z, axis=0)))
        if n < 1:
            raise ValueError(f'{asset}: no finite train batch states for clustering.')
        centroids, _ = kmeans2(z, n, iter=50, minit='++', seed=seed)
        centroids = centroids[np.argsort(centroids[:, 0])]
        models[asset] = dict(center=center, scale=scale, centroids=centroids)
    return models


def assign_clusters(frame, models):
    result = frame.copy()
    result['cluster'] = -1
    for asset, index in result.groupby('asset').groups.items():
        model = models[asset]
        z = (_state(result.loc[index]) - model['center']) / model['scale']
        result.loc[index, 'cluster'] = ((z[:, None, :] - model['centroids'])**2).sum(axis=2).argmin(axis=1)
    return result


def calibration_summary(library):
    rows = library.groupby('source_pool', sort=False).agg(
        windows=('success', 'size'), calibrated=('success', 'sum'))
    rows['success_rate'] = rows.calibrated / rows.windows
    return rows


def fit(dataset, config=None):
    config = settings(**(config or {}))
    check_batches(dataset, config)
    pieces, metadata = {}, []
    cutoff = pd.Timestamp(config['holdout_start'], tz='UTC')
    for segment, code, frame in data.segment_frames(dataset['history'], dataset['batches'], 'train'):
        if len(frame) - 1 < config['window']:
            continue
        if frame.interval_start.ge(cutoff).any():
            raise ValueError('Train contains held-out hours. Run prepare with the corrected batch split.')
        pool = dataset['pools'].loc[code].copy()
        pool['source_pool'], pool['symbol0'] = code, pool.asset
        pool.name = segment
        metadata.append(pool)
        pieces[segment] = frame
    if not metadata:
        raise ValueError('No complete train calibration windows.')
    meta = pd.DataFrame(metadata, index=list(pieces))
    library = core.fit_library(pieces, meta, config['window'], config['bucket_width'], None,
                               config['tolerance'], config['bridge_steps'], config['bridge_paths'],
                               config['seed'], config['k'])
    if library.start.ge(cutoff).any() or library.end.gt(cutoff).any():
        raise ValueError('Calibration crossed the fixed holdout boundary; no library will be published.')
    library = library.reset_index(drop=True)
    library['source_pool'] = library.pool.map(meta.source_pool)
    library['fee_bps'] = library.pool.map(meta.fee_bps).astype(int)
    library['row'] = np.arange(len(library))
    for code, row in calibration_summary(library).iterrows():
        print(f"{code}: success rate {row.success_rate:.1%}")
    models = prepare_models(library, config)
    eligible = set()
    for model in models.values():
        eligible.update(model.source.row.tolist())
    contexts = []
    for code, pool in tqdm(dataset['pools'].iterrows(), total=len(dataset['pools']), desc='Yearly GBM / jump contexts'):
        frame = dataset['history'][code]
        returns = np.log(frame.price).diff()
        continuous = frame.index.to_series().diff().eq(pd.Timedelta(hours=1))
        allowed = continuous & frame.split.eq('train') & frame.split.shift().eq('train')
        allowed &= frame.calendar_batch.eq(frame.calendar_batch.shift())
        years = frame.interval_start.dt.year
        allowed &= years.eq(years.shift())
        for year in sorted(years.loc[allowed].unique()):
            context_start = pd.Timestamp(f'{int(year)}-01-01', tz='UTC')
            context_end = pd.Timestamp(f'{int(year) + 1}-01-01', tz='UTC')
            if frame.interval_start.iloc[0] > context_start or frame.index[-1] < context_end:
                continue
            if context_end > pd.Timestamp(config['holdout_start'], tz='UTC'):
                continue
            values = returns.loc[allowed & years.eq(year)].to_numpy()
            initial = library.loc[library.index.isin(eligible) & library.source_pool.eq(code)
                                  & library.start.dt.year.eq(year)]
            if len(values) < 2 or initial.empty:
                continue
            price = estimate_gbm_returns(values)
            if price['sigma'] <= 0:
                continue
            contexts.append(dict(context=len(contexts), source_pool=code, asset=pool.asset,
                                 fee_bps=int(pool.fee_bps), year=int(year), train_hours=len(values),
                                 context_start=context_start, context_end=context_end,
                                 sigma=float(price['sigma']), drift=float(price['drift']),
                                 initials=initial.index.to_numpy(dtype=int),
                                 jumps=estimate_jump_returns(values)))
    contexts = pd.DataFrame(contexts).set_index('context') if contexts else pd.DataFrame()
    if contexts.empty:
        raise ValueError('No yearly train contexts with eligible initial profiles.')
    expected = set(zip(dataset['pools'].asset, dataset['pools'].fee_bps))
    if expected - set(zip(contexts.asset, contexts.fee_bps)):
        raise ValueError('A requested asset/fee class has no calibrated train context. Inspect success rates.')
    missing = set(dataset['pools'].index) - set(contexts.source_pool)
    if missing:
        raise ValueError(f'Source pools without a usable train context: {sorted(missing)}')
    train, validation = real_batches(dataset, 'train', config), real_batches(dataset, 'validation', config)
    if train.empty or validation.empty:
        raise ValueError('Both train and validation require historical profile windows.')
    clusters = fit_clusters(train, config['clusters'], config['seed'])
    reference = {}
    for asset, rows in contexts.groupby('asset'):
        per_pool = rows.assign(variance=rows.sigma**2).groupby('source_pool').variance.mean()
        reference[asset] = float(np.sqrt(per_pool.mean()))
    return dict(profiles=library, contexts=contexts, pools=dataset['pools'], clusters=clusters,
                holdout_start=str(cutoff), fit_end=str(library.end.max()),
                train=assign_clusters(train, clusters), validation=assign_clusters(validation, clusters),
                reference_sigma=reference)


def prepare_models(library, config):
    return {(asset, int(fee)): core.TransitionModel(rows, config['k'], history_order=library.attrs['history_order'])
            for (asset, fee), rows in library.groupby(['asset', 'fee_bps'], sort=True)}


def _counts(size, weights):
    values = size * np.asarray(weights, dtype=float)
    values /= np.sum(weights)
    result = np.floor(values).astype(int)
    result[np.argsort(-(values - result), kind='stable')[:size - result.sum()]] += 1
    return result


def scenario_plan(bank, config=None):
    config = settings(**(config or {}))
    pools, contexts = bank['pools'], bank['contexts']
    assets = [asset for asset, weight in config['asset_weights'].items() if weight > 0]
    asset_counts = _counts(config['paths'], [config['asset_weights'][asset] for asset in assets])
    groups = []
    for asset, count in zip(assets, asset_counts):
        fees = pools.loc[pools.asset.eq(asset)].fee_bps.value_counts().sort_index()
        counts = _counts(count, fees.to_numpy())
        for (fee, _), n in zip(fees.items(), counts):
            for tvl, size in zip(config['tvl_grid'], _counts(n, np.ones(len(config['tvl_grid'])))):
                groups.append((asset, int(fee), float(tvl), int(size)))
    stress = _counts(int(np.floor(config['paths'] * config['stress_share'] + .5)), [group[3] for group in groups])
    rng = np.random.default_rng(np.random.SeedSequence([config['seed'], 0x504C414E]))
    validation_rng = np.random.default_rng(np.random.SeedSequence([config['seed'], 0x56414C]))
    layouts = {(asset, int(fee)): {source: rows[['batch', 'observation_ranges']].to_dict('records')
                                for source, rows in group.groupby('source_pool', sort=False)}
               for (asset, fee), group in bank['validation'].groupby(['asset', 'fee_bps'], sort=False)}
    records = []
    for (asset, fee, tvl, count), jumps in zip(groups, stress):
        candidates = contexts.loc[contexts.asset.eq(asset) & contexts.fee_bps.eq(fee)]
        sources = candidates.source_pool.unique()
        references = list(layouts[(asset, fee)].values())
        for i in range(count):
            source = sources[int(rng.integers(len(sources)))]
            choices = candidates.loc[candidates.source_pool.eq(source)]
            context_id = int(choices.index[int(rng.integers(len(choices)))])
            context = contexts.loc[context_id]
            initial = int(context.initials[int(rng.integers(len(context.initials)))])
            left = int(rng.integers((config['dataset_steps'] - config['batch_steps']) // 24 + 1)) * 24
            choices_layout = references[int(validation_rng.integers(len(references)))]
            layout = choices_layout[int(validation_rng.integers(len(choices_layout)))]
            stress_path = (i + 1) * jumps // count > i * jumps // count
            fitted = context.jumps if stress_path else context
            records.append(dict(asset=asset, fee_bps=fee, tvl=tvl, context=context_id, initial=initial,
                                validation_left=left, validation_batch=layout['batch'],
                                validation_ranges=layout['observation_ranges'],
                                is_stress=stress_path, model='merton' if stress_path else 'gbm',
                                sigma=float(fitted['sigma']), drift=float(fitted['drift']),
                                gbm_sigma=float(context.sigma), gbm_drift=float(context.drift),
                                source_pool=source, context_year=int(context.year),
                                jump_intensity=float(context.jumps['intensity']) if stress_path else 0.,
                                jump_mean=float(context.jumps['jump_mean']) if stress_path else 0.,
                                jump_sigma=float(context.jumps['jump_sigma'] * config['jump_scale'][asset]) if stress_path else 0.))
    plan = pd.DataFrame(records).iloc[rng.permutation(len(records))].reset_index(drop=True)
    plan.index.name = 'path'
    return plan


_context = None


def initialize(bank, config, columns=None):
    global _context
    kernel()
    _context = bank, config, prepare_models(bank['profiles'], config), columns


def execute(job):
    path, record = job
    bank, config, models, columns = _context
    context = bank['contexts'].loc[record['context']]
    initial = bank['profiles'].loc[record['initial']]
    source = bank['pools'].loc[context.source_pool]
    pool = SimpleNamespace(symbol0=record['asset'], decimals0=int(source.decimals0),
                           decimals1=int(source.decimals1), fee_bps=int(record['fee_bps']))
    streams = np.random.SeedSequence([config['seed'], int(path), 0x50415448]).spawn(3)
    rng, jump_rng = np.random.default_rng(streams[0]), np.random.default_rng(streams[1])
    seed = int(streams[2].generate_state(1, dtype=np.uint32)[0])
    try:
        market, matches = core.generate(bank['profiles'], pool, float(initial.end_price),
                                        record['sigma'], record['drift'], config['dataset_steps'],
                                        window=config['window'], tvl=record['tvl'], k=config['k'], seed=seed,
                                        start='2025-01-01', rng=rng, bridge_steps=config['bridge_steps'],
                                        jump_params=context.jumps if record['is_stress'] else None, jump_rng=jump_rng,
                                        jump_scale=config['jump_scale'][record['asset']],
                                        _prepared=(models[(record['asset'], record['fee_bps'])], initial, pool), record_matches=False)
    except (ValueError, OverflowError, FloatingPointError) as error:
        raise ValueError(f"Scenario {path}, {record['asset']}, fee {record['fee_bps']}, "
                         f"TVL {record['tvl']:g}, context {context.source_pool}/{context.year}: {error}") from error
    attributes = market.attrs
    # pandas copies attrs on slicing and column access; jump-event lists are large.
    market.attrs = {}
    parts = data.observed_parts(market, record)
    metrics = dict(path=int(path), source_pool='', batch=f'synthetic:{path}', series='synthetic', split='validation',
                   asset=record['asset'], fee_bps=pool.fee_bps, is_stress=bool(record['is_stress']),
                   calendar_batch=-1, **batch_metrics(parts, pool, record['tvl']), **jump_metrics(market, attributes))
    cluster = bank['clusters'][record['asset']]
    z = (np.array([metrics[name] for name in STATE]) - cluster['center']) / cluster['scale']
    metrics['cluster'] = int(((z - cluster['centroids'])**2).sum(axis=1).argmin())
    counts = close_return_counts(market.price, bank['reference_sigma'][record['asset']])
    if columns is not None:
        market = market[columns]
        attributes = {key: value for key, value in attributes.items() if key != 'jump_events'}
    market.attrs.update(attributes, path=int(path), asset=record['asset'], fee_bps=int(record['fee_bps']),
                        tvl=float(record['tvl']), is_stress=bool(record['is_stress']),
                        validation_left=int(record['validation_left']), sigma=float(record['sigma']),
                        drift=float(record['drift']), decimals0=pool.decimals0, decimals1=pool.decimals1)
    return market, matches, metrics, counts


def generation_pool(bank, config, columns=None):
    kernel()
    return TaskPool(initialize, (bank, config, columns), config['workers'])


def generate(bank, plan, config=None, progress=True, runner=None):
    config = settings(**(config or {}))
    if runner is None:
        with generation_pool(bank, config) as pool:
            yield from generate(bank, plan, config, progress, pool)
        return
    jobs = ((int(path), row.to_dict()) for path, row in plan.iterrows())
    yield from tqdm(runner.map(execute, jobs), total=len(plan), desc='Yearly paths', disable=not progress)


def historical_counts(dataset, bank):
    records = []
    for _, code, frame in data.segment_frames(dataset['history'], dataset['batches'], 'validation'):
        pool = dataset['pools'].loc[code]
        counts = close_return_counts(frame.price.iloc[1:], bank['reference_sigma'][pool.asset])
        for bin_id, count in counts.items():
            records.append(dict(asset=pool.asset, fee_bps=int(pool.fee_bps), cohort='historical',
                                source_pool=code, bin=int(bin_id), count=int(count)))
    return pd.DataFrame(records)


def observation_weights(frame, pools, asset_weights=None):
    """Fixed asset/fee design; equal source-pool weights within each historical fee class."""
    if frame.empty:
        return np.array([])
    assets = pools.asset.value_counts()
    aw = {asset: 1 / len(assets) for asset in assets.index} if asset_weights is None else asset_weights
    classes = pools.groupby(['asset', 'fee_bps']).size()
    weights = np.zeros(len(frame))
    groups = frame.groupby(['asset', 'fee_bps'], sort=False).indices
    mass = 0.
    for (asset, fee), positions in groups.items():
        share = aw.get(asset, 0.) * classes.loc[(asset, fee)] / assets.loc[asset]
        subset = frame.iloc[positions]
        if subset.series.iloc[0] == 'historical':
            units = subset.groupby(['source_pool', 'batch', 'tvl'], dropna=False).size().rename('rows')
            counts = units.groupby(level='source_pool').size()
            keys = pd.MultiIndex.from_frame(subset[['source_pool', 'batch', 'tvl']])
            local = 1 / units.reindex(keys).to_numpy() / subset.source_pool.map(counts).to_numpy() / len(counts)
        else:
            counts = subset.path.value_counts()
            local = subset.path.map(1 / counts).to_numpy() / len(counts)
        weights[positions] = share * local
        mass += share
    return weights / mass if mass > 0 else weights


def bootstrap(frame, fields, pools, config=None):
    """Resample calendar groups for real batches and path IDs for synthetic batches; never refit."""
    config = settings(**(config or {}))
    rng = np.random.default_rng(np.random.SeedSequence([config['seed'], 0x424F4F54]))
    records = []
    for series, rows in frame.groupby('series'):
        rows = rows.reset_index(drop=True)
        weights = observation_weights(rows, pools, config['asset_weights'])
        cluster = rows.calendar_batch if series == 'historical' else rows.path
        for field in fields:
            values = rows[field].to_numpy(dtype=float)
            valid = np.isfinite(values) & (weights > 0)
            if not valid.any():
                continue
            grouped = pd.DataFrame(dict(group=cluster.to_numpy()[valid],
                                        numerator=values[valid] * weights[valid], denominator=weights[valid]))
            grouped = grouped.groupby('group')[['numerator', 'denominator']].sum()
            index = rng.integers(len(grouped), size=(config['bootstrap_repeats'], config['bootstrap_batches']))
            draws = grouped.numerator.to_numpy()[index].sum(axis=1) / grouped.denominator.to_numpy()[index].sum(axis=1)
            records.append(dict(series=series, metric=field,
                                mean=float(np.sum(values[valid] * weights[valid]) / weights[valid].sum()),
                                lo=float(np.quantile(draws, .025)), hi=float(np.quantile(draws, .975)),
                                batches=int(valid.sum()), groups=len(grouped),
                                values=np.quantile(draws, np.linspace(0, 1, 101)).tolist()))
    return pd.DataFrame(records)
