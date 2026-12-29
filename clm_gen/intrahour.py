"""Log-price bridges: exact endpoints, range-moment estimation from OHLC only."""

import numpy as np
from scipy.optimize import brentq

HOURS_PER_YEAR = 365 * 24


def bridge_noise(hours, steps, paths, rng, antithetic=False):
    if steps < 2 or paths < 1 or (antithetic and paths % 2):
        raise ValueError('Use steps >= 2 and an even number of calibration paths.')
    noise = rng.standard_normal((paths // 2 if antithetic else paths, hours, steps))
    if antithetic:
        noise = np.concatenate([noise, -noise])
    motion = np.concatenate([np.zeros((*noise.shape[:-1], 1)),
                             noise.cumsum(axis=-1) / np.sqrt(steps)], axis=-1)
    return motion - np.arange(steps + 1) / steps * motion[..., -1:]


def _log_paths(opening, closing, sigma, noise):
    time = np.arange(noise.shape[-1]) / (noise.shape[-1] - 1)
    return (opening[None, :, None] + (closing - opening)[None, :, None] * time
            + sigma / np.sqrt(HOURS_PER_YEAR) * noise)


def _join(initial, log_paths):
    paths = np.exp(log_paths).reshape(len(log_paths), -1)
    return np.concatenate([np.full((len(paths), 1), initial), paths], axis=1)


def fit_bridge(frame, steps=60, paths=16, rng=None):
    """Match mean squared log(H/L); volume is deliberately not an input to the fit."""
    rng = np.random.default_rng(42) if rng is None else rng
    bars = frame.iloc[1:]
    opening, closing = np.log(bars.open.to_numpy()), np.log(bars.price.to_numpy())
    target = np.mean(np.log(bars.high.to_numpy() / bars.low.to_numpy())**2)
    noise = bridge_noise(len(bars), steps, paths, rng, antithetic=True)

    def objective(sigma):
        values = _log_paths(opening, closing, sigma, noise)
        return np.mean(np.ptp(values, axis=-1)**2) - target

    if objective(0.) > 1e-12:
        raise ValueError('OHLC range is smaller than the open-to-close movement.')
    sigma = 0.
    if objective(0.) < 0:
        upper = np.sqrt(target * HOURS_PER_YEAR)
        while objective(upper) < 0:
            upper *= 2
        sigma = brentq(objective, 0., upper, xtol=1e-10)
    return sigma, _join(frame.price.iloc[0], _log_paths(opening, closing, sigma, noise))


def bridge_prices(prices, sigma, steps, rng):
    """Generate one conditional fine path; synthetic hours open at the previous close."""
    prices = np.asarray(prices)
    noise = bridge_noise(len(prices) - 1, steps, 1, rng)
    return _join(prices[0], _log_paths(np.log(prices[:-1]), np.log(prices[1:]), sigma, noise))[0]


def bridge_prices_with_jumps(prices, sigma, steps, rng, events):
    """Bridge the continuous component; retain both sides of each exact jump time."""
    prices = np.asarray(prices)
    events = np.asarray(events, dtype=float).reshape(-1, 2)
    hours = len(prices) - 1
    if not len(events):
        values = bridge_prices(prices, sigma, steps, rng)
        return values, np.r_[0, np.repeat(np.arange(1, hours + 1), steps + 1)], np.arange(hours + 1) * (steps + 1)
    jump_hours = np.floor(events[:, 0]).astype(int)
    totals = np.bincount(jump_hours, weights=events[:, 1], minlength=hours)
    noise = bridge_noise(hours, steps, 1, rng)
    logs = _log_paths(np.log(prices[:-1]), np.log(prices[1:]) - totals, sigma, noise)[0]
    grid = np.linspace(0., 1., steps + 1)
    values, groups, ends = [prices[0]], [0], [0]
    for hour in range(hours):
        local = events[jump_hours == hour].copy()
        local[:, 0] -= hour
        if not len(local):
            block = np.exp(logs[hour])
            block[0], block[-1] = prices[hour], prices[hour + 1]
            values.extend(block)
            groups.extend([hour + 1] * len(block))
            ends.append(len(values) - 1)
            continue
        block, cumulative, position = [prices[hour]], 0., 0
        for k in range(steps):
            left, value = grid[k], logs[hour, k]
            right, final = grid[k + 1], logs[hour, k + 1]
            while position < len(local) and local[position, 0] <= right:
                time, mark = local[position]
                if time == right:
                    value = final
                else:
                    weight = (time - left) / (right - left)
                    variance = (time - left) * (right - time) / (right - left)
                    value = (1 - weight) * value + weight * final + sigma * np.sqrt(variance / HOURS_PER_YEAR) * rng.standard_normal()
                block.append(np.exp(value + cumulative))
                cumulative += mark
                block.append(np.exp(value + cumulative))
                left, position = time, position + 1
            block.append(prices[hour + 1] if k == steps - 1 else np.exp(final + cumulative))
        values.extend(block)
        groups.extend([hour + 1] * len(block))
        ends.append(len(values) - 1)
    return np.asarray(values), np.asarray(groups), np.asarray(ends)
