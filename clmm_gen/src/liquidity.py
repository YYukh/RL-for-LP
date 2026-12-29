"""Bucket reserves, Gaussian liquidity profiles and their transfer to a new price path."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import shift

from ._compiled import kernel

PROFILE_FLOOR = 1e-60


def range_prices(low, high, count):
    upper = np.arange(high, low, -(high - low) / count)
    lower = shift(upper, -1, cval=low)
    return upper, lower, np.append(high, lower)


def x_Nd_best_pool(count, buckets, center, edges, weights):
    index = np.digitize(center, edges, right=True) - 1
    positions = np.tile(np.arange(count), (weights.shape[0], 1))
    placed = np.tile(np.zeros(count), (weights.shape[0], 1))
    half = buckets // 2
    right = np.where((positions >= index.reshape(-1, 1)) & (positions <= index.reshape(-1, 1) + half))
    left = np.where((positions < index.reshape(-1, 1)) & (positions > index.reshape(-1, 1) - half - 1))
    placed[right] = np.flip(weights[:, :half + 1], axis=1).flatten()
    placed[left] = np.flip(weights[:, half + 1:], axis=1).flatten()
    return placed


def _sum_plan(indices, columns, start=0, ids=None):
    """Prune zero subtrees while retaining NumPy's float64 pairwise sum order."""
    ids = np.arange(len(indices)) if ids is None else ids
    if not len(indices):
        return None
    if columns > 128:
        half = columns // 2 // 8 * 8
        at = np.searchsorted(indices, start + half)
        left = _sum_plan(indices[:at], half, start, ids[:at])
        right = _sum_plan(indices[at:], columns - half, start + half, ids[at:])
        return ('add', left, right) if left is not None and right is not None else left if right is None else right
    if columns < 8:
        return ('serial', ids)
    offsets, bulk = indices - start, columns - columns % 8
    lanes = [ids[(offsets < bulk) & (offsets % 8 == lane)] for lane in range(8)]
    return ('leaf', lanes, ids[offsets >= bulk])

@lru_cache(maxsize=4096)
def _cached_sum_plan(indices, columns):
    return kernel().sum_plan(_sum_plan(np.asarray(indices, dtype=int), columns))


def unit_fee_coefficients(prices, price_lower, price_upper, batch_size=1024):
    """Return per-bucket fees before gamma, for L=1 and epoch-end valuation."""
    prices = np.asarray(prices, dtype=float)
    price_lower, price_upper = np.asarray(price_lower), np.asarray(price_upper)
    coefficients = np.zeros(len(price_lower))
    if len(prices) < 2:
        return coefficients
    active = (price_lower < prices.max()) & (price_upper > prices.min())
    lower, upper = np.sqrt(price_lower[active]), np.sqrt(price_upper[active])
    for start in range(0, len(prices) - 1, batch_size):
        root = np.sqrt(np.clip(
            prices[start:start + batch_size + 1, None], price_lower[active], price_upper[active]
        ))
        token_x = 1 / root - 1 / upper
        token_y = root - lower
        work = np.zeros((len(root) - 1, len(price_lower)), dtype=token_x.dtype)
        work[:, active] = np.maximum(np.diff(token_x, axis=0), 0)
        incoming_x = work.sum(axis=0)
        work[:, active] = np.maximum(np.diff(token_y, axis=0), 0)
        coefficients += incoming_x * prices[-1] + work.sum(axis=0)
    return coefficients


def step_reserve_flows(prices, liquidity, price_lower, price_upper, batch_size=1024):
    """Author positive reserve differences, with the original float64 summation order."""
    prices = np.ascontiguousarray(prices, dtype=float)
    if len(prices) < 2:
        return np.empty((0, 2))
    price_lower = np.ascontiguousarray(price_lower, dtype=float)
    price_upper = np.ascontiguousarray(price_upper, dtype=float)
    indices = np.flatnonzero((price_lower < prices.max()) & (price_upper > prices.min()))
    values = np.ascontiguousarray(np.broadcast_to(liquidity, price_lower.shape), dtype=float)
    plan = _cached_sum_plan(tuple(indices), len(price_lower))
    return kernel().reserve_flows(prices, values, price_lower, price_upper, indices, plan)


def profile_basis(prices, width=10.):
    p = np.asarray(prices)
    center = np.mean(p)
    while center - width * 201 < 0:
        center += width
    count = max(650, int(np.ceil(max(p.max(), center) / width)) + 202)
    ranges = range_prices(0, count * width, count)
    index = np.digitize(p[0], ranges[2], right=True) - 1
    return p, center, ranges, index


def profile_weights(weights, basis):
    _, center, ranges, _ = basis
    placed = x_Nd_best_pool(len(ranges[0]), 401, center, ranges[2], np.atleast_2d(weights))
    return np.maximum(placed, PROFILE_FLOOR)


def capital_liquidity(weights, tvl, basis):
    """Author Li_Ei_max formula for capital weights already placed on the bucket grid."""
    prices, _, (upper, lower, _), index = basis
    price = prices[0]
    capital = tvl * np.atleast_2d(weights)
    liquidity = np.zeros(capital.shape)
    liquidity[:, :index] = (capital[:, :index] / price * np.sqrt(lower[:index] * upper[:index])
                            / (np.sqrt(upper[:index]) - np.sqrt(lower[:index])))
    liquidity[:, index:] = capital[:, index:] / (np.sqrt(upper[index:]) - np.sqrt(lower[index:]))
    if price != upper[index]:
        x = (np.sqrt(upper[index]) * np.sqrt(price)) / (np.sqrt(upper[index]) - np.sqrt(price))
        y = 1 / (np.sqrt(price) - np.sqrt(lower[index]))
        liquidity[:, index] = capital[:, index] / (price + x / y) * x
    return liquidity


def gaussian_weights(means, variances, buckets=401):
    coordinate = np.linspace(-3, 3, buckets)
    weights = np.exp(-(coordinate - np.asarray(means)[..., None])**2 / (2 * np.asarray(variances)[..., None]))
    weights /= weights.sum(axis=-1, keepdims=True)
    return np.maximum(weights, PROFILE_FLOOR)


def profile_components(basis, mu, variance):
    """Normalized profile and shape features from the same price grid."""
    prices, _, (upper, lower, _), _ = basis
    weights = gaussian_weights(mu, variance)
    placed = profile_weights(weights, basis)[0, ::-1]
    indices = np.searchsorted(np.cumsum(placed / placed.sum()), (np.arange(401) + .5) / 401)
    middle = ((upper + lower) / 2)[::-1][indices]
    profile = dict(lower=lower / prices[0], upper=upper / prices[0],
                   unit_L=capital_liquidity(profile_weights(weights, basis), 1., basis)[0] * np.sqrt(prices[0]),
                   quantiles=middle / prices[0])
    return profile, middle / prices[-1] - 1


def transferred_shape(prices, profile):
    p = np.asarray(prices)
    return profile['quantiles'] / (p[-1] / p[0]) - 1


def profile_domain(profile, relative_max):
    """Extend only background buckets beyond the historical numerical grid."""
    edge = profile['upper'][0]
    if relative_max <= edge:
        return profile
    width = edge - profile['lower'][0]
    count = int(np.floor((relative_max - edge) / width)) + 1
    upper = edge + width * np.arange(count, 0, -1)
    lower = upper - width
    unit = PROFILE_FLOOR * np.sqrt(lower * upper) / (np.sqrt(upper) - np.sqrt(lower))
    return dict(profile, lower=np.r_[lower, profile['lower']], upper=np.r_[upper, profile['upper']],
                unit_L=np.r_[unit, profile['unit_L']])


def transferred_arrays(prices, profile, tvl, pool):
    p = np.asarray(prices)
    relative = p / p[0]
    profile = profile_domain(profile, relative.max())
    flows = step_reserve_flows(relative, profile['unit_L'] * tvl, profile['lower'], profile['upper'])
    volume = np.concatenate(([0.], flows[:, 0] * relative[-1] + flows[:, 1]))
    edges = np.concatenate((profile['upper'][:1], profile['lower']))
    indices = np.digitize(relative, edges, right=True)
    active = np.concatenate(([0.], profile['unit_L'], [0.]))[indices]
    scale = 10.**((pool.decimals0 + pool.decimals1) / 2)
    return dict(price=p, liquidity=active * tvl / np.sqrt(p[0]) * scale,
                volume=volume, fees=volume * pool.fee_bps / 1e6, tvl=tvl)
