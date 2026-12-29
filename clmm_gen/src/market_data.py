"""Raw hourly observations, calendar holdout and disjoint weekly batches."""

from pathlib import Path

import numpy as np
import pandas as pd

# Source token order. Prices returned by load_history are always stable / risky.
POOLS = [
    ('E1', 'ethereum', '0xe0554a476a092703abdb3ef35c80e0d76d32939f', 'ETH', 'USDC', 'WETH', 6, 18, 100),
    ('E2', 'ethereum', '0xc7bbec68d12a0d1830360f8ec58fa599ba1b0e9b', 'ETH', 'WETH', 'USDT', 18, 6, 100),
    ('E3', 'arbitrum', '0xc6962004f452be9203591991d15f6b388e09e8d0', 'ETH', 'WETH', 'USDC', 18, 6, 500),
    ('E4', 'ethereum', '0x11b815efb8f581194ae79006d24e0d814b7697f6', 'ETH', 'WETH', 'USDT', 18, 6, 500),
    ('E5', 'base', '0x6c561b446416e1a00e8e93e221854d6ea4171372', 'ETH', 'WETH', 'USDC', 18, 6, 3000),
    ('B1', 'arbitrum', '0x5969efdde3cf5c0d9a88ae51e47d721096a97203', 'BTC', 'WBTC', 'USDT', 8, 6, 500),
    ('B2', 'base', '0xfbb6eed8e7aa03b138556eedaf5d271a5e1e43ef', 'BTC', 'USDC', 'cbBTC', 6, 8, 500),
    ('B3', 'ethereum', '0x99ac8ca7087fa4a2a1fb6357269965a2014abc35', 'BTC', 'WBTC', 'USDC', 8, 6, 3000),
    ('B4', 'ethereum', '0x56534741cd8b152df6d48adf7ac51f75169a83b2', 'BTC', 'WBTC', 'USDT', 8, 6, 500),
    ('B5', 'ethereum', '0x9db9e0e53058c89e5b94e29621a205198648425b', 'BTC', 'WBTC', 'USDT', 8, 6, 3000),
]
POOL_COLUMNS = ['code', 'chain', 'address', 'asset', 'symbol0', 'symbol1', 'decimals0', 'decimals1', 'fee_bps']
NUMERIC = ['open', 'high', 'low', 'close', 'sqrtPrice', 'liquidity', 'volumeToken0', 'volumeToken1', 'tvlUSD']
GROWTH = ['feeGrowthGlobal0X128', 'feeGrowthGlobal1X128']


def pool_table(selections=None):
    table = pd.DataFrame(POOLS if selections is None else selections, columns=POOL_COLUMNS).set_index('code')
    if table.empty or table.index.has_duplicates:
        raise ValueError('Select at least one pool; pool codes must be unique.')
    table['chain'], table['address'] = table.chain.str.lower(), table.address.str.lower()
    if table.duplicated(['chain', 'address']).any():
        raise ValueError('Each source pool may appear only once.')
    table['risk_first'] = ~table.symbol0.str.upper().isin(['USDC', 'USDT', 'DAI', 'USDS', 'USDE'])
    for code in table.index[~table.risk_first]:
        a, b = table.loc[code, ['symbol0', 'symbol1']]
        d0, d1 = table.loc[code, ['decimals0', 'decimals1']]
        table.loc[code, ['symbol0', 'symbol1', 'decimals0', 'decimals1']] = b, a, d1, d0
    return table


def load_registry(data, pools):
    columns = ['chain', 'version', 'pool_id', 'tvl_usd', 'selected_at']
    registry = pd.read_csv(Path(data) / 'dex_uni_pool_registry.csv', usecols=columns, dtype=str)
    registry['chain'], registry['pool_id'] = registry.chain.str.lower(), registry.pool_id.str.lower()
    registry = registry.loc[registry.version.str.lower().eq('v3')]
    registry = registry.sort_values('selected_at', kind='stable').drop_duplicates(['chain', 'pool_id'], keep='last')
    registry['tvl_usd'] = pd.to_numeric(registry.tvl_usd, errors='coerce')
    keys = pd.MultiIndex.from_frame(pools[['chain', 'address']])
    values = registry.set_index(['chain', 'pool_id']).tvl_usd.reindex(keys).to_numpy(dtype=float)
    invalid = ~np.isfinite(values) | (values <= 0)
    if invalid.any():
        raise ValueError(f'Update dex_uni_pool_registry.csv: missing or invalid TVL for {list(pools.index[invalid])}.')
    return pools.assign(tvl_usd=values)


def _growth(values):
    integers = values.map(lambda x: int(x) if pd.notna(x) and str(x).lstrip('-').isdigit() else np.nan)
    return integers.astype(object).diff().astype(float) / 2**128


def load_history(data, pools):
    columns = ['_chain', '_pool_id', '_protocol', '_version', '_ingested_at', 'periodStartUnix', *NUMERIC, *GROWTH]
    path = Path(data) / 'dex_pool_hour_data_raw.csv'
    parts = []
    addresses = set(pools.address)
    for chunk in pd.read_csv(path, usecols=lambda name: name in columns, dtype=str, chunksize=100_000):
        parts.append(chunk.loc[chunk._pool_id.str.lower().isin(addresses)
                               & chunk._protocol.str.lower().eq('uniswap') & chunk._version.str.lower().eq('v3')])
    raw = pd.concat(parts, ignore_index=True)
    required = set(columns) - set(GROWTH)
    if not required.issubset(raw.columns):
        raise ValueError(f'Missing raw fields: {sorted(required - set(raw.columns))}')
    for name in ['periodStartUnix', *NUMERIC]:
        raw[name] = pd.to_numeric(raw[name], errors='coerce')
    raw['_chain'], raw['_pool_id'] = raw._chain.str.lower(), raw._pool_id.str.lower()
    raw = raw.sort_values('_ingested_at', kind='stable').drop_duplicates(
        ['_chain', '_pool_id', 'periodStartUnix'], keep='last')
    frames, audit = {}, []
    for code, pool in pools.iterrows():
        rows = raw.loc[raw._chain.eq(pool.chain) & raw._pool_id.eq(pool.address)].copy()
        if rows.empty:
            raise ValueError(f'{code}: no raw hourly data for {pool.chain}/{pool.address}')
        rows = rows.sort_values('periodStartUnix')
        clock = np.isfinite(rows.periodStartUnix) & rows.periodStartUnix.gt(0)
        rows = rows.loc[clock].copy()
        rows.index = pd.to_datetime(rows.periodStartUnix, unit='s', utc=True)
        ohlc = rows[['open', 'high', 'low', 'close']].copy()
        valid_ohlc = (np.isfinite(ohlc) & ohlc.gt(0)).all(axis=1)
        # sqrtPrice uses source token decimals, before canonical token order.
        d0, d1 = (pool.decimals0, pool.decimals1) if pool.risk_first else (pool.decimals1, pool.decimals0)
        price = (rows.sqrtPrice / 2**96)**2 * 10.**(d0 - d1)
        direct = np.isclose(ohlc.close, price, rtol=1e-6, atol=0)
        inverse = np.isclose(ohlc.close, np.divide(1., price, out=np.full(len(price), np.nan), where=price.gt(0)),
                             rtol=1e-6, atol=0)
        turn = inverse & ~direct & valid_ohlc
        ohlc.loc[turn, ['open', 'high', 'low', 'close']] = 1 / ohlc.loc[turn, ['open', 'low', 'high', 'close']].to_numpy()
        bounds = (ohlc.low.le(ohlc.open) & ohlc.low.le(ohlc.close)
                  & ohlc.high.ge(ohlc.open) & ohlc.high.ge(ohlc.close))
        positive = np.isfinite(rows[['sqrtPrice', 'liquidity', 'tvlUSD']]).all(axis=1)
        positive &= rows.sqrtPrice.gt(0) & rows.liquidity.gt(0) & rows.tvlUSD.gt(0)
        volume = rows.volumeToken1 if pool.risk_first else rows.volumeToken0
        usable = valid_ohlc & bounds & (direct | inverse) & positive & np.isfinite(volume) & volume.ge(0)
        adjacent = rows.index.to_series().diff().eq(pd.Timedelta(hours=1))
        moving = ohlc.high.gt(ohlc.low) | (adjacent & price.ne(price.shift()))
        volume_conflict = volume.eq(0) & moving & usable
        market = pd.DataFrame(dict(price=price, liquidity=rows.liquidity, volume=volume,
                                   fees=volume * pool.fee_bps / 1e6, tvl=rows.tvlUSD), index=rows.index)
        market[['open', 'high', 'low']] = ohlc[['open', 'high', 'low']]
        market['close'] = market.price
        market = market.loc[usable.to_numpy()].copy()
        if market.empty:
            raise ValueError(f'{code}: no usable observations after OHLC, L, volume and TVL checks.')
        if not pool.risk_first:
            market['price'] = 1 / market.price
            market[['open', 'high', 'low', 'close']] = 1 / market[['open', 'low', 'high', 'close']].to_numpy()
        for token in [0, 1]:
            source = token if pool.risk_first else 1 - token
            values = rows.get(GROWTH[source], pd.Series(np.nan, index=rows.index))
            delta = _growth(values) * 10.**((pool.decimals0 + pool.decimals1) / 2 - pool[f'decimals{token}'])
            market[f'fee_growth{token}'] = delta.where(rows.index.to_series().diff().eq(pd.Timedelta(hours=1)))
        market['fee_growth'] = market.price * market.fee_growth0 + market.fee_growth1
        market['volume_conflict'] = volume_conflict
        market['interval_start'] = market.index
        market.index = (market.index + pd.Timedelta(hours=1)).rename('timestamp')
        active = np.flatnonzero(market.volume.gt(0).to_numpy())
        if not len(active):
            raise ValueError(f'{code}: no positive volume in usable history.')
        leading_zero_hours = int(active[0])
        market = market.iloc[leading_zero_hours:].copy()
        frames[code] = market
        audit.append(dict(code=code, raw_hours=len(rows), usable_hours=len(market),
                          bad_ohlc=int((~valid_ohlc).sum()), bad_bounds=int((valid_ohlc & ~bounds).sum()),
                          bad_price=int((valid_ohlc & ~(direct | inverse)).sum()),
                          bad_depth_or_tvl=int((~positive).sum()),
                          leading_zero_volume_hours=leading_zero_hours,
                          zero_volume_price_moves=int(market.volume_conflict.sum()),
                          gaps=int(market.index.to_series().diff().gt(pd.Timedelta(hours=1)).sum()),
                          start=str(market.interval_start.iloc[0]), end=str(market.index[-1])))
    return frames, pd.DataFrame(audit).set_index('code')


def split_batches(histories, batch_steps=168, train_fraction=.8, holdout_start='2026-01-01', seed=42):
    if batch_steps < 24 or batch_steps % 24 or not 0 < train_fraction < 1:
        raise ValueError('Batch duration must be whole days, at least 24 hours; use 0 < train_fraction < 1.')
    cutoff = pd.Timestamp(holdout_start, tz='UTC')
    origin = pd.Timestamp('1970-01-05', tz='UTC')
    duration = pd.Timedelta(hours=batch_steps)
    groups = set()
    for history in histories.values():
        dates = history.loc[history.interval_start.lt(cutoff), 'interval_start']
        groups.update(((dates - origin) // duration).tolist())
    groups = np.array(sorted(groups), dtype=np.int64)
    years = np.array([(origin + int(group) * duration).year for group in groups])
    rng = np.random.default_rng(seed)
    validation = set()
    for year in np.unique(years):
        candidates = groups[years == year].copy()
        rng.shuffle(candidates)
        count = int(round(len(candidates) * (1 - train_fraction)))
        validation.update(candidates[:count].tolist())
    metadata = []
    result = {}
    for code, history in histories.items():
        frame = history.copy()
        group = (frame.interval_start - origin) // duration
        frame['calendar_batch'] = group.to_numpy(dtype=np.int64)
        frame['split'] = np.where(frame.interval_start.ge(cutoff), 'holdout',
                                  np.where(group.isin(validation), 'validation', 'train'))
        discontinuity = frame.index.to_series().diff().ne(pd.Timedelta(hours=1))
        discontinuity |= frame.calendar_batch.ne(frame.calendar_batch.shift())
        discontinuity |= frame.split.ne(frame.split.shift())
        discontinuity |= frame.interval_start.dt.year.ne(frame.interval_start.dt.year.shift())
        run = discontinuity.cumsum()
        frame['segment'] = [f'{code}:{int(value)}' for value in run]
        result[code] = frame
        for segment, part in frame.groupby('segment', sort=False):
            metadata.append(dict(segment=segment, source_pool=code, split=part.split.iloc[0],
                                 calendar_batch=int(part.calendar_batch.iloc[0]),
                                 start=part.interval_start.iloc[0], end=part.index[-1], hours=len(part),
                                 complete=len(part) == batch_steps))
    return result, pd.DataFrame(metadata).set_index('segment')


def boundary(frame):
    """Use the first observed open as the initial price; no other split supplies a boundary."""
    first = frame.iloc[[0]].copy()
    first.index = pd.DatetimeIndex([frame.interval_start.iloc[0]], name='timestamp')
    for name in ['price', 'open', 'high', 'low', 'close']:
        first[name] = float(frame.open.iloc[0])
    for name in ['volume', 'fees', 'fee_growth0', 'fee_growth1', 'fee_growth']:
        first[name] = 0.
    return pd.concat([first, frame])


def segment_frames(histories, metadata, split, complete=False):
    rows = metadata.loc[metadata.split.eq(split)]
    if complete:
        rows = rows.loc[rows.complete]
    selected = set(rows.index)
    for code, history in histories.items():
        for segment, frame in history.groupby('segment', sort=False):
            if segment in selected:
                if not frame.split.eq(split).all():
                    raise ValueError('A saved segment crosses train/validation/holdout. Rebuild data with prepare.')
                yield segment, code, boundary(frame)


def batch_frames(histories, metadata, split, window=24):
    """Calendar batches of complete profile windows; gaps remain separate pieces."""
    groups = {}
    for segment, code, frame in segment_frames(histories, metadata, split):
        steps = (len(frame) - 1) // window * window
        if steps:
            calendar = int(metadata.loc[segment, 'calendar_batch'])
            groups.setdefault((code, calendar), []).append(frame.iloc[-steps - 1:])
    for (code, calendar), parts in groups.items():
        yield f'{code}:{calendar}', code, calendar, parts


def observed_parts(market, record):
    left = int(record['validation_left'])
    return [market.iloc[left + int(a):left + int(b) + 1]
            for a, b in record['validation_ranges']]


def flatten(histories):
    return pd.concat([frame.assign(source_pool=code) for code, frame in histories.items()]).reset_index()


def unflatten(frame):
    return {code: part.drop(columns='source_pool').set_index('timestamp').sort_index()
            for code, part in frame.groupby('source_pool', sort=False)}


def fixed_tvl_history(dataset):
    history = {}
    for code, frame in dataset['history'].items():
        frame = frame.copy(deep=False)
        frame['tvl'] = float(dataset['pools'].loc[code, 'tvl_usd'])
        history[code] = frame
    return dict(dataset, history=history)
